# Explainable Hybrid Machine Learning Framework for Network Intrusion Detection

A web dashboard and Python pipeline for analyzing network-traffic CSV files with a stacked ensemble of Random Forest, Gradient Boosting, and LSTM classifiers. SHAP is used to summarize feature importance, and the dashboard presents attack estimates, confidence, predicted attack classes, and suspicious records.

> **Use responsibly:** This is a research and demonstration project, not a production security product. Validate it with your own datasets and operational requirements before relying on its results.

## Features

- Train a multi-class model pipeline from one or more labeled CSV files.
- Balance training classes with SMOTE where applicable.
- Combine base-model probabilities with a Logistic Regression meta-classifier.
- Analyze CSV traffic and configure the attack-ratio threshold.
- Display attack summaries, attack-type distribution, suspicious rows, and SHAP feature importance.
- View trained model status through a health-check endpoint.

## Architecture

1. **Random Forest** and **Gradient Boosting** classifiers generate class probabilities.
2. An **LSTM** model generates additional class probabilities.
3. A **Logistic Regression meta-classifier** combines those probabilities into the final prediction.
4. **SHAP** produces a feature-importance summary for the dashboard.

## Requirements

- Python 3.10 is recommended (the pinned TensorFlow version requires a compatible Python release).
- Packages listed in [`requirements.txt`](requirements.txt).
- Labeled network-traffic CSV data for training. No training dataset is included.

## Installation

Create and activate a virtual environment, then install the project dependencies:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On macOS or Linux, activate the environment with:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Train the models

Provide one or more CSV files with a label column named `Label`, `label`, `class`, `Attack`, or `attack_cat`. Training uses numeric columns as model features; ensure the input features are suitable and consistent with the data you will analyze.

```bash
python train_model.py --csv path/to/train.csv
```

Multiple input files and optional training settings are supported:

```bash
python train_model.py --csv path/to/train1.csv path/to/train2.csv --epochs 10 --rf-trees 150
```

The script writes trained artifacts and evaluation outputs to `models/` by default. Training can be computationally intensive; the pipeline samples up to 500,000 rows per input file.

## Run the dashboard

The repository includes model artifacts in [`models/`](models/). If the artifacts are missing or you want models trained for your dataset, run the training step first.

```bash
python app.py
```

Open [http://127.0.0.1:5002](http://127.0.0.1:5002), select a network-traffic CSV, set the attack threshold, and choose **Analyze Traffic**.

The backend also exposes:

- `GET /api/health` — reports whether the expected model files are present.
- `POST /api/predict` — accepts a multipart upload with a `file` CSV and a `threshold` value between `0` and `1`.

For inference, the CSV must contain the numeric feature columns used when training the supplied models.

## Security and privacy

- **Local development only:** `app.py` starts Flask with debug mode enabled and binds to `0.0.0.0`. Do not expose this development server to the internet or an untrusted network. Use a properly configured production server and deployment security controls before any deployment.
- **Uploaded data:** uploaded CSV files are saved under `uploads/`. Treat traffic captures as sensitive, restrict access to the machine, and remove files when they are no longer needed. The `uploads/` directory is excluded from Git.
- **Model artifacts:** the `.pkl` files use Python pickle. Only load model files from a source you trust; unpickling untrusted files can execute code.
- **Training data:** obtain datasets lawfully and remove sensitive information before training or sharing.
- **Public repository:** do not commit credentials, private traffic captures, or other sensitive data.

## Repository layout

```text
app.py              Flask API and dashboard server
app.js              Dashboard interactions and result rendering
index.html          Dashboard interface
style.css           Dashboard styles
hybrid_ids.py       Training, prediction, and explainability pipeline
train_model.py      Model-training command-line interface
models/             Model artifacts and evaluation visualizations
requirements.txt    Pinned Python dependencies
uploads/            Runtime uploads (ignored by Git)
```

## Limitations

Predictions depend on the training dataset, feature quality, and class distribution. The attack threshold is the proportion of rows classified as attacks that determines the dashboard's overall status; it is not a per-record confidence cutoff. Results should be reviewed by qualified operators and must not be treated as a guarantee that traffic is safe or malicious.
