# Document Classification & Routing

Classifies an English document as a **Complaint**, **Contract** or **Service Request** and suggests the department that should receive it. Documents the model is not sure about are flagged for a person to check.

**Live demo:** https://doc-router.streamlit.app/

## How it works

```
Document (text, .txt or .pdf)
   -> split into chunks of about 60 words
   -> model on every chunk   (DistilBERT, or TF-IDF + Logistic Regression)
   -> majority vote          (label + confidence)
   -> routing rules          (department + action)
```

The baseline cleans and lemmatizes the text and uses TF-IDF features with Logistic Regression. DistilBERT (`distilbert-base-uncased`, fine-tuned, weights on Hugging Face, see `MODEL_LINK.md`) reads the text directly. The app lets the user choose the model in the sidebar. DistilBERT is used when `torch` and `transformers` are installed; otherwise, or if it fails to load, the app falls back to the baseline.

### Long documents and PDFs

The models were trained on texts of 30 to 70 words, and DistilBERT reads at most 128 tokens, so a long document is not classified in one piece. Instead:

1. The text of a PDF is extracted (`src/pdf_utils.py`), or a pasted or `.txt` text is used as is.
2. The text is split into chunks of about 60 words (`src/chunking.py`). A very short last chunk is merged into the previous one.
3. Every chunk is classified.
4. The document type is decided by **majority vote**. The confidence is the mean probability of the winning type over all chunks, and the **agreement** is the share of chunks that voted for it.

When the chunks disagree, the confidence drops, the document is sent for review, and the app warns that it may mix several types. PDFs that contain only images (scans) are not supported, because there is no OCR.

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

1,873 documents from three public sources, one per class:

| Class           | Source                         |
|-----------------|--------------------------------|
| Complaint       | CFPB consumer complaints       |
| Contract        | CUAD contract clauses          |
| Service Request | IT support tickets             |

1,873 documents in total (949 Complaint, 486 Contract, 438 Service Request), split into train / validation / test (1311 / 281 / 281 rows) with no overlap. A separate set of 30 hand-written documents (10 per class, `data/manual_test.csv`) is used only for evaluation and is never used for training.

## Results

| Evaluation                      | Baseline (TF-IDF + LR) | DistilBERT |
|---------------------------------|------------------------|------------|
| Validation, accuracy            | 0.979                  | see `notebooks/` |
| Test split, accuracy            | 0.982 (macro F1 0.982) | see `notebooks/` |
| Hand-written set, accuracy      | 0.633                  | 0.77       |
| Hand-written set, Service Request recall | 0.30          | 0.30       |

The baseline numbers come from `python -m src.train_baseline` and `python -m src.eval_manual` on the current data. The threshold study (`results/threshold_study.csv`) shows how many documents are auto-routed at each threshold: on the hand-written set, a threshold of 0.85 auto-routes 37% of the documents with no mistakes, and the rest go to a person.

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

The app needs the trained baseline at `models/baseline.joblib`, which is included in the repository. To also use DistilBERT, install its extra packages. The weights are downloaded from Hugging Face the first time (about 250 MB):

```bash
pip install -r requirements-distilbert.txt
```

To retrain the baseline:

```bash
python -m src.train_baseline
```

To evaluate on the hand-written set:

```bash
python -m src.eval_manual --csv data/manual_test.csv
```

Experiments are tracked with MLflow (experiment `doc-router`). Run `mlflow ui` to browse them.


## Experiment tracking

Baseline models were compared with MLflow (experiment `doc-router`). TF-IDF with Logistic Regression scored best on the validation split. The differences between the baseline variants are small because the split is easy; see Known limitations. The screenshots below were taken on an earlier version of the dataset.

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
src/          preprocessing, training, prediction, chunking, PDF reading, routing, evaluation
tests/        unit tests (routing, chunking, PDF reading, prediction, models)
```

## Deployment

The app is deployed on Streamlit Community Cloud from the `main` branch, entry point `app/streamlit_app.py`, dependencies in `app/requirements.txt`. The baseline model always works there; DistilBERT is available only when `torch` and `transformers` are installed (see `requirements-distilbert.txt`).

## Future work

- **More realistic Service Request data.** Generate or collect more varied Service Requests so that the model learns the meaning and not the style of one source. This is the main way to fix the weak recall on Service Requests.
- **Instruction-tuned LLM.** Test an instruction-tuned LLM (zero-shot or few-shot) as a comparison with the fine-tuned DistilBERT.
- **Scanned PDFs.** Add OCR so that PDFs made of images can be read.
- **Better long documents.** Split by paragraphs or sections instead of a fixed number of words.

## Team

Rawan, Eman, Malak and Yasmin.