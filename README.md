# SMS Spam Detector

An end-to-end machine learning project that classifies SMS messages as **spam** or **ham** (not spam) with a calibrated probability score and serves predictions over a FastAPI REST API.

## How the Pipeline Works (`TF-IDF -> Classifier -> API`)

1. **Data Ingestion (`src/data.py`)**: Downloads the [UCI SMS Spam Collection](https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip), removes null/blank rows and exact duplicates (5,572 raw rows -> 5,158 unique messages), and encodes `spam = 1`, `ham = 0`.
2. **Feature Extraction & Modeling (`src/train.py`, `src/evaluate.py`)**:
   - Uses a stratified 80/20 train/test split (`random_state=42`) so the held-out test set never leaks into preprocessing, model selection, or tuning.
   - Vectorizes raw text with `TfidfVectorizer` (unigrams and bigrams, `sublinear_tf=True`, `min_df=2` after tuning).
   - Benchmarks **Logistic Regression**, **Multinomial Naive Bayes**, and **Linear SVM** with 5-fold stratified cross-validation on the training split only.
   - Tunes the best model (**Linear SVM**) using `GridSearchCV` and wraps it in `CalibratedClassifierCV` (fit on the training split only) so `/predict` outputs calibrated probabilities.
   - Saves the trained pipeline to `models/spam_model.joblib`, metrics to `models/metrics.json`, and the test confusion matrix to `models/confusion_matrix.png`.
3. **Serving (`src/app.py`)**: Loads `models/spam_model.joblib` once at startup via FastAPI's `lifespan` handler, validates inputs (non-empty, max 1,000 characters), enables CORS, and exposes `GET /health` and `POST /predict`.

## Project Structure

```text
.
├── data/                   # Raw UCI dataset (git-ignored)
├── models/                 # Saved model, metrics.json, confusion_matrix.png (git-ignored)
├── src/
│   ├── __init__.py
│   ├── data.py             # Download + load + clean
│   ├── train.py            # 5-fold CV comparison + GridSearchCV + save
│   ├── evaluate.py         # Test metrics + confusion matrix PNG
│   └── app.py              # FastAPI REST service
├── tests/
│   └── test_api.py         # Pytest endpoint & validation tests
├── frontend/               # React + Vite web UI
├── Dockerfile
├── .dockerignore
├── Makefile
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup

### Using Python `venv` (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Using Python `venv` (Linux / macOS)

```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```

*(If `make` is installed, you can run `make setup`, `make data`, `make train`, `make test`, and `make serve`.)*

## Training & Evaluation

Download and clean the dataset, then train, tune, and evaluate the classifier:

```powershell
.\.venv\Scripts\python.exe -m src.data
.\.venv\Scripts\python.exe -m src.train
```

This outputs:
- `models/spam_model.joblib`
- `models/metrics.json`
- `models/confusion_matrix.png`

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

## Serving the API

Start the FastAPI server with Uvicorn:

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.app:app --host 0.0.0.0 --port 8000
```

Interactive API docs are available at `http://127.0.0.1:8000/docs`.

## Frontend (React + Vite)

With the FastAPI server running on port `8000`, install and start the React UI:

```powershell
npm --prefix frontend install
npm --prefix frontend run dev
```

Open `http://127.0.0.1:5173` in your browser. To point to a different backend URL, set `VITE_API_URL` before starting Vite.

### Example `curl` Requests

**Health check:**

```bash
curl -s http://127.0.0.1:8000/health
```

Response:
```json
{"status":"ok","model_loaded":true}
```

**Spam example:**

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"URGENT! You have won a FREE 1000 cash prize! Call 09061701461 now to claim."}'
```

Response:
```json
{"spam":true,"probability":1.0}
```

**Non-spam (ham) example:**

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"Hey, are we still meeting for lunch at 12:30 today?"}'
```

Response:
```json
{"spam":false,"probability":0.006}
```

## Docker

Build and run the containerized API (requires a running Docker daemon and trained `models/spam_model.joblib`):

```bash
docker build -t sms-spam-detector .
docker run --rm -p 8000:8000 sms-spam-detector
```

## Final Metrics

- **Dataset (cleaned & deduplicated)**: 5,158 messages — 4,516 ham (87.55%), 642 spam (12.45%)
- **Split**: 4,126 train / 1,032 held-out test (stratified, `random_state=42`)

### 5-Fold Cross-Validation (Training Split Only)

| Model | Mean F1 | Std F1 | Mean Precision | Mean Recall |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression (`class_weight="balanced"`) | 0.9279 | 0.0113 | 0.9165 | 0.9397 |
| Multinomial Naive Bayes | 0.6133 | 0.0392 | 1.0000 | 0.4435 |
| **Linear SVM (`class_weight="balanced"`)** | **0.9413** | **0.0132** | **0.9598** | **0.9241** |

- **Selected & Tuned Model**: `linear_svm` (calibrated with `CalibratedClassifierCV`)
- **Best `GridSearchCV` F1**: `0.9452` (`clf__C=1.0`, `tfidf__min_df=2`, `tfidf__ngram_range=[1, 2]`, `tfidf__sublinear_tf=True`)

### Held-Out Test Set (1,032 Samples)

- **Precision (spam)**: `0.9440`
- **Recall (spam)**: `0.9219`
- **F1 Score (spam)**: `0.9328`
- **Accuracy**: `0.9835`
- **Confusion Matrix** (`rows = actual [ham, spam]`, `cols = predicted [ham, spam]`):
  ```text
  [[897,   7],
   [ 10, 118]]
  ```
