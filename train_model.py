import sys
import re
import pickle
import logging
from pathlib import Path
from typing import Tuple, Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    classification_report, confusion_matrix
)

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import MODELS_DIR, DATA_DIR, VECTORIZER_PATH, MODEL_PATH
from src.utils import logger

def generate_synthetic_dataset(n_samples: int = 10000, save_path: Optional[Path] = None) -> pd.DataFrame:
    """Generate a runnable synthetic corpus mimicking phishing vs. legitimate patterns."""
    np.random.seed(42)
    phishing_templates = [
        "URGENT: Your {bank} account has been suspended. Verify now at {url}",
        "Dear Customer, unusual activity detected. Login immediately: {url}",
        "Security Alert: Password expired. Click here to update: {url}",
        "Confirm your account details to avoid suspension. Visit {url}",
        "You have a pending refund. Process here: {url}",
        "Invoice #{num} attached. View payment details: {url}",
        "Your package delivery failed. Reschedule at {url}",
        "Action Required: Update your payment information at {url}",
        "Limited time offer! Verify account for reward: {url}",
        "Critical: Unauthorized access attempt. Secure account: {url}",
        "Your {service} account will be deleted. Confirm identity: {url}",
    ]
    legitimate_templates = [
        "Hi {name}, can we reschedule our meeting to {time}?",
        "Please find the quarterly report attached for your review.",
        "Thanks for your order! Your confirmation number is {num}.",
        "Meeting reminder: Team sync at {time} in Conference Room B.",
        "Happy Birthday {name}! Hope you have a great day.",
        "Your Amazon order has shipped and will arrive by {date}.",
        "Newsletter: Weekly updates from the engineering team.",
        "Invitation: Join us for the annual company picnic on {date}.",
        "Please review the attached contract and send feedback.",
        "Your subscription to {service} has been renewed successfully.",
        "The pull request #{num} has been approved by {name}.",
    ]
    names = ["Alice", "Bob", "Charlie", "Diana", "Eve", "Frank", "Grace"]
    banks = ["Chase", "Wells Fargo", "Bank of America", "PayPal", "Venmo"]
    services = ["Netflix", "Spotify", "GitHub", "AWS", "Slack"]
    urls_phishing = [
        "http://secure-verify-{num}.tk/login",
        "http://{num}.192.168.1.1/bank/signin",
        "https://account-update-{num}.xyz/verify",
        "http://login-{num}.suspicious.ru/auth",
        "https://secure-{num}-banking.ml/confirm",
        "http://verify-{num}.tk/login.html",
    ]
    urls_legit = [
        "https://github.com/company/repo/pull/{num}",
        "https://aws.amazon.com/console/dashboard",
        "https://www.chase.com/online-banking",
        "https://docs.google.com/document/edit",
        "https://slack.com/signin",
        "https://www.linkedin.com/in/{name}",
    ]

    data, labels = [], []
    n_phishing = n_samples // 2
    n_legit = n_samples - n_phishing

    fmt_kwargs = {
        "bank": np.random.choice(banks), "name": np.random.choice(names),
        "time": "3:00 PM", "date": "2024-12-01", "service": np.random.choice(services),
        "num": np.random.randint(1000, 9999),
        "url": "http://placeholder.url"
    }

    for _ in range(n_phishing):
        tpl = np.random.choice(phishing_templates)
        kwargs = {
            "bank": np.random.choice(banks),
            "name": np.random.choice(names),
            "time": "3:00 PM",
            "date": "2024-12-01",
            "service": np.random.choice(services),
            "num": np.random.randint(1000, 9999),
        }
        kwargs["url"] = np.random.choice(urls_phishing).format(**kwargs)
        data.append(tpl.format(**kwargs))
        labels.append(1)

    for _ in range(n_legit):
        tpl = np.random.choice(legitimate_templates)
        kwargs = {
            "bank": np.random.choice(banks),
            "name": np.random.choice(names),
            "time": "3:00 PM",
            "date": "2024-12-01",
            "service": np.random.choice(services),
            "num": np.random.randint(1000, 9999),
        }
        kwargs["url"] = np.random.choice(urls_legit).format(**kwargs)
        data.append(tpl.format(**kwargs))
        labels.append(0)

    df = pd.DataFrame({"text": data, "label": labels}).sample(frac=1, random_state=42).reset_index(drop=True)
    if save_path:
        df.to_csv(save_path, index=False)
        logger.info(f"Synthetic dataset saved to {save_path}")
    return df

def preprocess_text(text: str) -> str:
    """Token-aware preprocessing: replace URLs/emails/numbers to prevent overfitting."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'https?://\S+', 'URLTOKEN', text)
    text = re.sub(r'\S+@\S+\.\S+', 'EMAILTOKEN', text)
    text = re.sub(r'\b\d+\b', 'NUMTOKEN', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def load_data(csv_path: Optional[Path] = None) -> pd.DataFrame:
    if csv_path and csv_path.exists():
        logger.info(f"Loading dataset from {csv_path}")
        df = pd.read_csv(csv_path)
        if not {"text", "label"}.issubset(df.columns):
            raise ValueError("CSV must contain 'text' and 'label' columns")
        return df
    logger.info("No dataset found; generating synthetic training data...")
    return generate_synthetic_dataset(n_samples=10000, save_path=DATA_DIR / "synthetic_phishing.csv")

def train_and_evaluate(df: pd.DataFrame) -> Tuple[TfidfVectorizer, LogisticRegression, dict]:
    logger.info(f"Dataset: {len(df)} samples | Distribution:\n{df['label'].value_counts()}")
    df["clean_text"] = df["text"].apply(preprocess_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )

    logger.info("Vectorizing with TF-IDF...")
    vectorizer = TfidfVectorizer(
        max_features=15000, ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    logger.info("Training Logistic Regression...")
    model = LogisticRegression(
        max_iter=1000, class_weight="balanced", C=1.0, solver="lbfgs", random_state=42
    )
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)
    y_proba = model.predict_proba(X_test_vec)[:, 1]

    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1_score": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
    }

    logger.info("=" * 50)
    logger.info("EVALUATION METRICS")
    logger.info("=" * 50)
    for k, v in metrics.items():
        logger.info(f"{k.upper():12s}: {v}")
    logger.info("\n" + classification_report(y_test, y_pred))
    logger.info("Confusion Matrix:\n" + str(confusion_matrix(y_test, y_pred)))
    return vectorizer, model, metrics

def save_models(vectorizer: TfidfVectorizer, model: LogisticRegression) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(VECTORIZER_PATH, "wb") as f:
        pickle.dump(vectorizer, f)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    logger.info("Models serialized successfully.")

def main() -> None:
    try:
        df = load_data(DATA_DIR / "phishing_dataset.csv")
        vectorizer, model, metrics = train_and_evaluate(df)
        save_models(vectorizer, model)
        logger.info("Training pipeline completed.")
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        raise

if __name__ == "__main__":
    main()