# Phishing Detector

Rule-based + ML phishing detection for emails and URLs, with a FastAPI backend and Streamlit dashboard.

## Project layout

```
phishing-detector/
├── api/                  # FastAPI inference backend
├── frontend/             # Streamlit interactive dashboard
├── src/                  # Feature extraction & scoring
├── tests/                # pytest suite
├── models/               # Serialized artifacts (generated at runtime)
├── data/                 # Datasets (generated at runtime)
├── train_model.py        # End-to-end training pipeline
├── requirements.txt
└── README.md
```

## Setup

```bash
cd phishing-detector
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Train

```bash
python train_model.py
```

Creates a sample dataset under `data/` and saves `models/phishing_model.joblib`.

## Run API

```bash
uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

- Health: `GET /health`
- Analyze: `POST /analyze` with JSON `{"text": "...", "url": "optional"}`
- Docs: http://127.0.0.1:8000/docs

## Run dashboard

```bash
streamlit run frontend/app.py
```

## Tests

```bash
pytest
```
