import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import re
from typing import List

import streamlit as st
from streamlit.components.v1 import html

from src.analyzer import EmailAnalyzer
from src.utils import split_raw_email

st.set_page_config(
    page_title="Phishing Detection Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .risk-critical { color: #ff4b4b; font-weight: 700; font-size: 1.4rem; }
    .risk-high { color: #ff9f43; font-weight: 700; font-size: 1.4rem; }
    .risk-medium { color: #feca57; font-weight: 700; font-size: 1.4rem; }
    .risk-low { color: #1dd1a1; font-weight: 700; font-size: 1.4rem; }
    .flag-box { background-color: #fff3cd; padding: 0.6rem; margin: 0.3rem 0; border-radius: 0.3rem; border-left: 4px solid #ffc107; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def get_analyzer() -> EmailAnalyzer:
    return EmailAnalyzer()

def get_risk_color(level: str) -> str:
    return {"Critical": "#ff4b4b", "High": "#ff9f43", "Medium": "#feca57", "Low": "#1dd1a1"}.get(level, "#8395a7")

def render_gauge(score: float, risk_level: str):
    color = get_risk_color(risk_level)
    html(f"""
    <div style="text-align:center; padding:10px;">
        <div style="font-size:3.5rem; font-weight:bold; color:{color};">{score:.1f}%</div>
        <div style="font-size:1.4rem; color:{color};" class="risk-{risk_level.lower()}">{risk_level} RISK</div>
        <div style="width:100%; background:#e9ecef; height:28px; border-radius:14px; margin-top:12px; overflow:hidden;">
            <div style="width:{score}%; background:{color}; height:100%; transition:width 0.6s ease;"></div>
        </div>
    </div>
    """, height=160)

def highlight_text(text: str, keywords: List[str]) -> str:
    if not keywords:
        return text.replace("\n", "<br>")
    highlighted = text
    for kw in keywords:
        pattern = re.compile(re.escape(kw), re.IGNORECASE)
        highlighted = pattern.sub(
            f'<mark style="background:#ff6b6b; color:white; padding:1px 4px; border-radius:3px;">{kw}</mark>',
            highlighted
        )
    return highlighted.replace("\n", "<br>")

def main():
    st.title("🛡️ AI-Powered Email Phishing Detector")
    st.caption("Production-grade multi-layer analysis: NLP + URL Heuristics + Header Authentication")

    analyzer = get_analyzer()

    with st.sidebar:
        st.header("📋 Quick Tests")
        if st.button("🐟 Load Phishing Sample"):
            st.session_state.full_email = """From: security@paypa1-verify.com
To: victim@example.com
Subject: Urgent: Account Suspension Notice
Return-Path: <bounce@malicious-server.tk>
Authentication-Results: spf=fail; dkim=fail; dmarc=fail

Dear Customer,

We detected unusual activity on your account. Your account has been temporarily suspended.
Please verify your identity immediately by clicking the link below:

http://192.168.1.1/login/verify?session=expired&user=admin

Failure to verify within 24 hours will result in permanent account closure.

Sincerely,
Security Team"""
            st.rerun()

        if st.button("✅ Load Legitimate Sample"):
            st.session_state.full_email = """From: sarah@company.com
To: team@company.com
Subject: Q3 Roadmap Review
Return-Path: <sarah@company.com>
Authentication-Results: spf=pass; dkim=pass; dmarc=pass

Hi Team,

Please review the attached Q3 roadmap document before our sync on Friday.
The latest commits are on the main branch: https://github.com/company/repo/pull/342

Let me know if you have any questions.

Best,
Sarah"""
            st.rerun()

        st.divider()
        st.info("""
        **Layers:**
        1. **ML Text**: TF-IDF + Logistic Regression
        2. **URL Heuristics**: IP hosts, suspicious TLDs, obfuscation
        3. **Header Auth**: SPF/DKIM/DMARC + domain alignment
        """)

    col_input, col_results = st.columns([1, 1])

    with col_input:
        st.subheader("📧 Email Input")
        is_full_raw = st.checkbox("Input contains full raw email (auto-split headers)", value=True)

        default_text = st.session_state.get("full_email", "")
        user_input = st.text_area(
            "Paste email here",
            value=default_text,
            height=320,
            placeholder="Paste raw email or body text..."
        )

        analyze_btn = st.button("🚀 Analyze Email", type="primary", use_container_width=True)

    if analyze_btn and user_input.strip():
        with st.spinner("Running multi-layer analysis..."):
            try:
                if is_full_raw:
                    raw_headers, email_body = split_raw_email(user_input)
                else:
                    raw_headers, email_body = "", user_input

                result = analyzer.analyze(email_body, raw_headers if raw_headers.strip() else None)

                with col_results:
                    st.subheader("📊 Risk Assessment")
                    render_gauge(result.overall_score, result.risk_level)

                    st.markdown("### Score Breakdown")
                    c1, c2, c3 = st.columns(3)
                    c1.metric("ML Text", f"{result.ml_score:.1f}%")
                    c2.metric("URL Risk", f"{result.url_score:.1f}%")
                    c3.metric("Header Risk", f"{result.header_score:.1f}%")
                    st.caption(f"ML Confidence: {result.ml_confidence:.1f}%")

                st.divider()
                st.subheader("🚩 Detected Indicators")
                if result.flags:
                    for flag in result.flags:
                        st.markdown(f'<div class="flag-box">⚠️ {flag}</div>', unsafe_allow_html=True)
                else:
                    st.success("No suspicious indicators detected.")

                st.subheader("📧 Analyzed Body")
                st.markdown(
                    f'<div style="border:1px solid #ddd; padding:10px; border-radius:5px; background:#fafafa;">'
                    f'{highlight_text(email_body, result.highlighted_keywords)}</div>',
                    unsafe_allow_html=True
                )

                if result.suspicious_urls:
                    st.subheader("🔗 URL Analysis")
                    for u in result.suspicious_urls:
                        with st.expander(f"{u.url} — Risk: {u.risk_score:.0f}%"):
                            for f in u.flags:
                                st.write(f"• {f}")

                if result.header_analysis and (result.header_analysis.flags or result.header_analysis.spf_status):
                    st.subheader("📨 Header Authentication")
                    ha = result.header_analysis
                    auth_cols = st.columns(3)
                    auth_cols[0].write(f"{'🟢' if ha.spf_status=='pass' else '🔴' if ha.spf_status else '⚪'} SPF: {ha.spf_status or 'N/A'}")
                    auth_cols[1].write(f"{'🟢' if ha.dkim_status=='pass' else '🔴' if ha.dkim_status else '⚪'} DKIM: {ha.dkim_status or 'N/A'}")
                    auth_cols[2].write(f"{'🟢' if ha.dmarc_status=='pass' else '🔴' if ha.dmarc_status else '⚪'} DMARC: {ha.dmarc_status or 'N/A'}")
                    if ha.domain_mismatch:
                        st.error(f"Domain Mismatch: From (`{ha.from_domain}`) vs Return-Path (`{ha.return_path_domain}`)")

                with st.expander("🔧 Raw JSON Response"):
                    import json
                    from dataclasses import asdict
                    st.json(asdict(result))

            except Exception as exc:
                st.error(f"Analysis failed: {exc}")
                st.exception(exc)
    elif analyze_btn:
        st.warning("Please provide email content to analyze.")

if __name__ == "__main__":
    main()