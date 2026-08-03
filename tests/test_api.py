import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import subprocess
import pytest
from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture(scope="module", autouse=True)
def ensure_model():
    """Train model artifacts if missing so tests are self-contained."""
    result = subprocess.run(
        [sys.executable, "train_model.py"],
        capture_output=True,
        text=True,
        cwd=str(Path(__file__).resolve().parent.parent),
    )
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr)
        raise RuntimeError("train_model.py failed during test setup")
    yield


@pytest.fixture(scope="module")
def client(ensure_model):
    # Context manager triggers FastAPI startup so EmailAnalyzer loads
    with TestClient(app) as c:
        yield c


class TestHealth:
    def test_health(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["model_loaded"] is True


class TestPredict:
    def test_phishing_high_risk(self, client):
        payload = {
            "email_body": (
                "URGENT: Your PayPal account has been suspended. "
                "Click here to verify: http://192.168.1.1/login.php?user=admin"
            ),
            "raw_headers": (
                "From: security@paypa1-verify.com\n"
                "Return-Path: <bounce@malicious-server.tk>\n"
                "Authentication-Results: spf=fail; dkim=fail; dmarc=fail"
            )
        }
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert data["risk_level"] in ("High", "Critical")
        assert data["overall_score"] > 50
        assert len(data["suspicious_urls"]) > 0
        assert any("fail" in f for f in data["flags"])

    def test_legitimate_low_risk(self, client):
        payload = {
            "email_body": (
                "Hi team, please review the quarterly report attached. "
                "The repo is at https://github.com/company/project. Thanks!"
            ),
            "raw_headers": (
                "From: alice@company.com\n"
                "Return-Path: <alice@company.com>\n"
                "Authentication-Results: spf=pass; dkim=pass; dmarc=pass"
            )
        }
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert data["risk_level"] in ("Low", "Medium")
        assert data["overall_score"] < 60

    def test_empty_body_bad_request(self, client):
        resp = client.post("/predict", json={"email_body": "   "})
        assert resp.status_code == 400

    def test_no_headers_ok(self, client):
        resp = client.post("/predict", json={"email_body": "Just a simple test email."})
        assert resp.status_code == 200
        assert resp.json()["header_score"] == 0.0