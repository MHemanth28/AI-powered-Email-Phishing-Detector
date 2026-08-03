import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"

MODELS_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)

VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.pkl"
MODEL_PATH = MODELS_DIR / "phishing_classifier.pkl"

# Risk thresholds
RISK_LOW = 30.0
RISK_MEDIUM = 60.0
RISK_HIGH = 85.0

# Combined score weights
ML_WEIGHT = 0.50
URL_WEIGHT = 0.30
HEADER_WEIGHT = 0.20

SUSPICIOUS_TLDS = {
    ".tk", ".ml", ".ga", ".cf", ".gq", ".top", ".xyz",
    ".click", ".link", ".work", ".date", ".racing", ".loan",
    ".download", ".men", ".stream", ".bid", ".ren"
}

SUSPICIOUS_KEYWORDS = [
    "verify", "account", "login", "update", "secure", "banking",
    "confirm", "suspend", "unusual activity", "password", "credential",
    "limited time", "urgent action", "click here", "validate",
    "immediately", "alert", "warning", "restricted", "locked"
]