# Document Classification & Routing

Classifies an English document as a **Complaint**, **Contract** or **Service Request** and suggests the department that should receive it. Documents the model is not sure about are flagged for a person to check.

**Live demo:** https://doc-router.streamlit.app/

## How it works

```
Document text
   -> cleaning and lemmatization
   -> TF-IDF features
   -> Logistic Regression  (label + confidence)
   -> routing rules        (department + action)
```

| Document type   | Department       |
|-----------------|------------------|
| Complaint       | Customer Service |
| Contract        | Legal            |
| Service Request | IT / Operations  |

The routing rules live in `configs/routing.yaml`:

| Confidence        | Action         |
|-------------------|----------------|
| 0.85 or more      | Auto-routed    |
| 0.60 to 0.85      | Needs review   |
| Below 0.60        | Manual review  |

![Architecture](docs/architecture.png)

**Escalation:** a Complaint or Service Request that contains one of the keywords `urgent`, `lawsuit`, `attorney`, `fraud` is marked high priority and sent to the Escalation department. Contracts are excluded because real contracts use these words in ordinary clauses.

## Data

About 1,860 documents from three public sources, one per class:

| Class           | Source                         |
|-----------------|--------------------------------|
| Complaint       | CFPB consumer complaints       |
| Contract        | CUAD contract clauses          |
| Service Request | IT support tickets             |

Split into train / validation / test (1303 / 279 / 280 rows) with no overlap. A separate set of 30 hand-written documents (10 per class, `data/manual_test.csv`) is used only for evaluation and is never used for training.

## Results

| Evaluation                      | Baseline (TF-IDF + LR) | DistilBERT |
|---------------------------------|------------------------|------------|
| Test split, macro F1            | about 0.997            | not reported here |
| Hand-written set, accuracy      | 0.60                   | 0.77       |
| Hand-written set, Service Request recall | 0.10          | 0.30       |

### Known limitations

Each class comes from a single source, so the models partly learn the style of the source instead of the meaning of the document. The test split is therefore very easy, and the hand-written set shows the real weakness: Service Requests are often classified as Complaints. Treat results that are not auto-routed as suggestions for a person to check. More realistic Service Request data is the main way to improve this.

## Run it locally

```bash
git clone https://github.com/eimmmo/Document-Classification-Routing.git
cd Document-Classification-Routing
pip install -r requirements.txt
python -m pytest
streamlit run app/streamlit_app.py
```

The app needs the trained model at `models/baseline.joblib`, which is included in the repository. To retrain it:

```bash
python -m src.train_baseline
```

To evaluate on the hand-written set:

```bash
python -m src.eval_manual --csv data/manual_test.csv
```

Experiments are tracked with MLflow (experiment `doc-router`). Run `mlflow ui` to browse them.


## Experiment tracking

Baseline models were compared with MLflow (experiment `doc-router`). TF-IDF with Logistic Regression scored best on the validation split. The differences are small (macro F1 from 0.993 to 0.9965) because the split is easy; see Known limitations.

![MLflow runs](docs/mlflow_runs.png)
![MLflow comparison](docs/mlflow_compare.png)

## Project structure

```
app/          Streamlit app and its requirements
configs/      routing.yaml (routes, thresholds, escalation)
data/         datasets and splits
models/       trained baseline model
notebooks/    EDA and DistilBERT training
results/      benchmark and error-analysis tables
src/          preprocessing, training, prediction, routing, evaluation
tests/        unit tests for the routing rules
```

## Deployment

The app is deployed on Streamlit Community Cloud from the `main` branch, entry point `app/streamlit_app.py`, dependencies in `app/requirements.txt`.

## Team

Rawan, Eman, Malak and Yasmin.