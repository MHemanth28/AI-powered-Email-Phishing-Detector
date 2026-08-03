import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import logging
from typing import Optional, List

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.analyzer import EmailAnalyzer, AnalysisResult
from src.utils import logger

app = FastAPI(
    title="AI-Powered Phishing Detection API",
    description="Production-grade email phishing detection with ML and heuristic analysis",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

analyzer: Optional[EmailAnalyzer] = None

@app.on_event("startup")
async def startup_event():
    global analyzer
    try:
        analyzer = EmailAnalyzer()
        logger.info("API startup complete.")
    except Exception as exc:
        logger.error(f"Startup failed: {exc}")
        raise

@app.on_event("shutdown")
async def shutdown_event():
    logger.info("API shutdown.")

class EmailRequest(BaseModel):
    email_body: str = Field(..., min_length=1, description="Raw email body text")
    raw_headers: Optional[str] = Field(None, description="Optional raw RFC 5322 headers")

class URLAnalysisResponse(BaseModel):
    url: str
    risk_score: float
    flags: List[str]

class HeaderAnalysisResponse(BaseModel):
    spf_status: Optional[str]
    dkim_status: Optional[str]
    dmarc_status: Optional[str]
    domain_mismatch: bool
    from_domain: Optional[str]
    return_path_domain: Optional[str]
    reply_to_domain: Optional[str]
    risk_score: float
    flags: List[str]

class PredictionResponse(BaseModel):
    overall_score: float
    risk_level: str
    ml_score: float
    url_score: float
    header_score: float
    ml_confidence: float
    highlighted_keywords: List[str]
    flags: List[str]
    suspicious_urls: List[URLAnalysisResponse]
    header_analysis: Optional[HeaderAnalysisResponse]

@app.get("/health", status_code=status.HTTP_200_OK)
async def health_check():
    return {"status": "healthy", "model_loaded": analyzer is not None, "version": "1.0.0"}

@app.post("/predict", response_model=PredictionResponse, status_code=status.HTTP_200_OK)
async def predict(request: EmailRequest):
    if analyzer is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded."
        )
    if not request.email_body or not request.email_body.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Email body cannot be empty."
        )
    try:
        result = analyzer.analyze(request.email_body, request.raw_headers)
        ha = result.header_analysis
        header_resp = HeaderAnalysisResponse(
            spf_status=ha.spf_status, dkim_status=ha.dkim_status, dmarc_status=ha.dmarc_status,
            domain_mismatch=ha.domain_mismatch, from_domain=ha.from_domain,
            return_path_domain=ha.return_path_domain, reply_to_domain=ha.reply_to_domain,
            risk_score=ha.risk_score, flags=ha.flags
        ) if ha else None

        return PredictionResponse(
            overall_score=result.overall_score,
            risk_level=result.risk_level,
            ml_score=result.ml_score,
            url_score=result.url_score,
            header_score=result.header_score,
            ml_confidence=result.ml_confidence,
            highlighted_keywords=result.highlighted_keywords,
            flags=result.flags,
            suspicious_urls=[URLAnalysisResponse(url=u.url, risk_score=u.risk_score, flags=u.flags) for u in result.suspicious_urls],
            header_analysis=header_resp
        )
    except Exception as exc:
        logger.error(f"Prediction error: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal analysis error: {str(exc)}"
        )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)