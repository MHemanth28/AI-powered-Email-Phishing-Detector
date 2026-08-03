import re
import pickle
import logging
from typing import List, Dict, Optional, Tuple
from urllib.parse import urlparse
from dataclasses import dataclass, field
from pathlib import Path

from src.config import (
    SUSPICIOUS_TLDS, SUSPICIOUS_KEYWORDS, VECTORIZER_PATH, MODEL_PATH,
    ML_WEIGHT, URL_WEIGHT, HEADER_WEIGHT, RISK_LOW, RISK_MEDIUM, RISK_HIGH
)
from src.utils import extract_urls, sanitize_text, logger

@dataclass
class URLAnalysis:
    url: str
    risk_score: float
    flags: List[str] = field(default_factory=list)

@dataclass
class HeaderAnalysis:
    spf_status: Optional[str] = None
    dkim_status: Optional[str] = None
    dmarc_status: Optional[str] = None
    domain_mismatch: bool = False
    from_domain: Optional[str] = None
    return_path_domain: Optional[str] = None
    reply_to_domain: Optional[str] = None
    risk_score: float = 0.0
    flags: List[str] = field(default_factory=list)

@dataclass
class AnalysisResult:
    overall_score: float
    risk_level: str
    ml_score: float
    url_score: float
    header_score: float
    suspicious_urls: List[URLAnalysis] = field(default_factory=list)
    header_analysis: Optional[HeaderAnalysis] = None
    ml_confidence: float = 0.0
    highlighted_keywords: List[str] = field(default_factory=list)
    flags: List[str] = field(default_factory=list)

class EmailAnalyzer:
    def __init__(self, model_path: Path = MODEL_PATH, vectorizer_path: Path = VECTORIZER_PATH):
        self.model: Optional[object] = None
        self.vectorizer: Optional[object] = None
        self._load_models(model_path, vectorizer_path)

    def _load_models(self, model_path: Path, vectorizer_path: Path) -> None:
        try:
            with open(vectorizer_path, "rb") as f:
                self.vectorizer = pickle.load(f)
            with open(model_path, "rb") as f:
                self.model = pickle.load(f)
            logger.info("ML artifacts loaded.")
        except FileNotFoundError as exc:
            raise RuntimeError(f"Missing model artifact: {exc.filename}. Run train_model.py first.") from exc
        except Exception as exc:
            logger.error(f"Model load error: {exc}")
            raise

    def analyze_text(self, text: str) -> Tuple[float, float, List[str]]:
        """Return (phishing_score_0_100, confidence_0_100, keywords)."""
        if not text or not text.strip():
            return 0.0, 0.0, []
        try:
            X = self.vectorizer.transform([sanitize_text(text)])
            proba = self.model.predict_proba(X)[0]
            phishing_prob = proba[1] if len(proba) > 1 else proba[0]
            score = float(phishing_prob * 100)
            confidence = float(max(proba) * 100)
            keywords = [kw for kw in SUSPICIOUS_KEYWORDS if kw in text.lower()]
            return score, confidence, keywords
        except Exception as exc:
            logger.error(f"ML inference error: {exc}")
            return 0.0, 0.0, []

    def analyze_urls(self, text: str) -> Tuple[float, List[URLAnalysis]]:
        urls = extract_urls(text)
        if not urls:
            return 0.0, []
        analyses: List[URLAnalysis] = []
        total = 0.0
        for url in urls:
            analysis = self._analyze_single_url(url)
            analyses.append(analysis)
            total += analysis.risk_score
        return total / len(urls), analyses

    def _analyze_single_url(self, url: str) -> URLAnalysis:
        flags: List[str] = []
        score = 0.0
        try:
            parsed = urlparse(url)
            hostname = (parsed.hostname or "").lower()
            if not hostname:
                return URLAnalysis(url=url, risk_score=50.0, flags=["Unparseable URL"])

            # IP literal
            if re.match(r"^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$", hostname):
                score += 40.0
                flags.append("IP address used as hostname")

            # Suspicious TLD
            if any(hostname.endswith(tld) for tld in SUSPICIOUS_TLDS):
                score += 30.0
                flags.append("Suspicious top-level domain")

            # Excessive subdomains
            parts = hostname.split(".")
            if len(parts) > 4:
                score += 20.0
                flags.append(f"Excessive subdomains ({len(parts)} levels)")

            # Length
            if len(url) > 100:
                score += 10.0
                flags.append("Unusually long URL")

            # @ symbol trick
            if "@" in url:
                score += 35.0
                flags.append("URL contains '@' symbol (credential harvest pattern)")

            # Suspicious path keywords
            path_lower = (parsed.path or "").lower()
            for kw in ("login", "signin", "verify", "account", "update", "secure", "confirm"):
                if kw in path_lower:
                    score += 10.0
                    flags.append(f"Suspicious path keyword: '{kw}'")
                    break

            # Unencrypted
            if url.startswith("http:"):
                score += 5.0
                flags.append("Unencrypted HTTP connection")

            # Non-standard port
            if parsed.port and parsed.port not in (80, 443):
                score += 10.0
                flags.append(f"Non-standard port: {parsed.port}")

            # Shortener
            shorteners = ("bit.ly", "tinyurl", "t.co", "goo.gl", "ow.ly", "short.link", "buff.ly")
            if any(s in hostname for s in shorteners):
                score += 15.0
                flags.append("URL shortener detected")

            score = min(score, 100.0)
        except Exception as exc:
            logger.error(f"URL analysis error for {url}: {exc}")
            flags.append("Malformed or obfuscated URL")
            score = 50.0
        return URLAnalysis(url=url, risk_score=score, flags=flags)

    def analyze_headers(self, raw_headers: str) -> HeaderAnalysis:
        if not raw_headers or not raw_headers.strip():
            return HeaderAnalysis()
        result = HeaderAnalysis()
        result.spf_status = self._parse_auth_result(raw_headers, "spf")
        result.dkim_status = self._parse_auth_result(raw_headers, "dkim")
        result.dmarc_status = self._parse_auth_result(raw_headers, "dmarc")

        from_hdr = self._extract_header_value(raw_headers, "From")
        rp_hdr = self._extract_header_value(raw_headers, "Return-Path")
        rt_hdr = self._extract_header_value(raw_headers, "Reply-To")

        result.from_domain = self._extract_domain(from_hdr)
        result.return_path_domain = self._extract_domain(rp_hdr)
        result.reply_to_domain = self._extract_domain(rt_hdr)

        flags: List[str] = []
        score = 0.0

        for mechanism, status in [("SPF", result.spf_status), ("DKIM", result.dkim_status), ("DMARC", result.dmarc_status)]:
            if status and status != "pass":
                delta = 25 if mechanism == "DMARC" else 20
                score += delta
                flags.append(f"{mechanism} {status}")

        if result.from_domain and result.return_path_domain:
            if result.from_domain != result.return_path_domain:
                score += 30.0
                flags.append(f"From/Return-Path mismatch: {result.from_domain} vs {result.return_path_domain}")
                result.domain_mismatch = True

        if result.from_domain and result.reply_to_domain:
            if result.from_domain != result.reply_to_domain:
                score += 25.0
                flags.append(f"From/Reply-To mismatch: {result.from_domain} vs {result.reply_to_domain}")

        result.risk_score = min(score, 100.0)
        result.flags = flags
        return result

    def _extract_header_value(self, headers: str, name: str) -> Optional[str]:
        pattern = re.compile(rf"^{re.escape(name)}:\s*(.+)$", re.MULTILINE | re.IGNORECASE)
        match = pattern.search(headers)
        return match.group(1).strip() if match else None

    def _extract_domain(self, header_value: Optional[str]) -> Optional[str]:
        if not header_value:
            return None
        match = re.search(r"@([\w.-]+\.[a-zA-Z]{2,})", header_value)
        if match:
            return match.group(1).lower()
        match = re.search(r"([\w.-]+\.[a-zA-Z]{2,})", header_value)
        return match.group(1).lower() if match else None

    def _parse_auth_result(self, header: str, mechanism: str) -> Optional[str]:
        pattern = re.compile(rf"{mechanism}=([a-zA-Z]+)", re.IGNORECASE)
        match = pattern.search(header)
        return match.group(1).lower() if match else None

    def analyze(self, email_body: str, raw_headers: Optional[str] = None) -> AnalysisResult:
        ml_score, ml_confidence, keywords = self.analyze_text(email_body)
        url_score, url_analyses = self.analyze_urls(email_body)
        header_analysis = self.analyze_headers(raw_headers) if raw_headers else HeaderAnalysis()
        header_score = header_analysis.risk_score

        overall = (ml_score * ML_WEIGHT + url_score * URL_WEIGHT + header_score * HEADER_WEIGHT)
        overall = min(100.0, max(0.0, overall))

        if overall >= RISK_HIGH:
            level = "Critical"
        elif overall >= RISK_MEDIUM:
            level = "High"
        elif overall >= RISK_LOW:
            level = "Medium"
        else:
            level = "Low"

        all_flags = list(set(keywords + [f for u in url_analyses for f in u.flags] + header_analysis.flags))

        return AnalysisResult(
            overall_score=round(overall, 2),
            risk_level=level,
            ml_score=round(ml_score, 2),
            url_score=round(url_score, 2),
            header_score=round(header_score, 2),
            suspicious_urls=url_analyses,
            header_analysis=header_analysis,
            ml_confidence=round(ml_confidence, 2),
            highlighted_keywords=keywords,
            flags=all_flags
        )