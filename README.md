# Document Classification & Routing System (Doc-Router)

An NLP-based system that automatically classifies incoming English documents into three categories: **Complaint, Contract, and Service Request**, and recommends the appropriate department for handling each document.

The system combines classical Machine Learning and Transformer-based NLP models with confidence-based routing rules to automate document handling while keeping uncertain predictions under human supervision.

**Live Demo:** [Doc-Router on Streamlit](https://doc-router.streamlit.app/)

**Hugging Face Model:** [Fine-tuned DistilBERT Model](https://huggingface.co/yasmynaltrby/distilbert-document-routing)

---

## Project Overview

Doc-Router simplifies document management by identifying document types, estimating prediction confidence, and directing documents to the appropriate departments.

### Project Infographic

The following infographic presents an overview of the project, its main components, and its functionality.

![Doc-Router Infographic](assets/Document%20Classification%20%26%20Routing%20-%20Infographic%20-%20slide%201%20%281%29.png)

## How It Works

The system follows a multi-stage document processing and classification pipeline:

```text
Incoming Document
       |
       v
Text Extraction
(Pasted Text / TXT / PDF)
       |
       v
Text Chunking
(Approximately 60 words)
       |
       v
Document Classification
(DistilBERT or TF-IDF + Naive Bayes)
       |
       v
Majority Voting
(Label + Confidence + Agreement)
       |
       v
Routing Rules
       |
       v
Department + Recommended Action
```

### System Architecture

The architecture diagram illustrates the document processing workflow, classification, confidence-based routing, and escalation mechanism.

![System Architecture](docs/architecture.png)

### Document Processing

The system accepts pasted text, `.txt`, and `.pdf` documents.

1. **Text Extraction:** PDF text is extracted using `src/pdf_utils.py`.
2. **Text Chunking:** Documents are divided into chunks of approximately 60 words using `src/chunking.py`.
3. **Classification:** Each chunk is independently classified using the selected model.
4. **Majority Voting:** The final document category is determined by the majority of chunk predictions.
5. **Confidence Calculation:** The confidence score is calculated as the average probability of the winning class across all chunks.
6. **Agreement:** Measures the proportion of chunks that voted for the winning category.
7. **Intelligent Routing:** The routing layer recommends the destination department and appropriate action.

Very short final chunks are merged into the previous chunk.

When chunks disagree, confidence may decrease, and the document can be flagged for human review.

**PDF Limitation:** Scanned PDFs containing only images are not currently supported because OCR is not implemented.

## Document Categories & Department Routing

| Document Type | Target Department | Data Source |
|---|---|---|
| Complaint | Customer Service | CFPB Consumer Complaints |
| Contract | Legal | CUAD |
| Service Request | IT / Operations | Customer Support Tickets |

## Confidence-Based Routing

Routing rules are configurable and stored in `configs/routing.yaml`.

| Confidence Score | Action | Description |
|---|---|---|
| 0.85 or above | `route_auto` | Automatically route the document |
| 0.60 to below 0.85 | `review_needed` | Send for human review |
| Below 0.60 | `manual` | Require manual classification and routing |

For every document, the system returns:

- `document_type`: Predicted document category.
- `confidence`: Confidence score of the prediction.
- `route_to`: Recommended destination department.
- `action`: Recommended routing decision.

### Escalation Rules

A Complaint or Service Request containing any of the following keywords is marked as high priority and sent to the Escalation department:

- `urgent`
- `lawsuit`
- `attorney`
- `fraud`

Contracts are excluded because these terms may naturally appear in contract clauses.

## Dataset

The final dataset (Version 2) contains **1,873 documents** collected from three public sources.

### Dataset Distribution

| Document Category | Number of Documents | Data Source |
|---|---:|---|
| Complaint | 949 | CFPB |
| Contract | 486 | CUAD |
| Service Request | 438 | Customer Support Tickets |
| **Total** | **1,873** | |

The dataset was divided using stratified sampling with a random seed of 42.

| Dataset Split | Documents | Percentage |
|---|---:|---:|
| Training | 1,311 | 70% |
| Validation | 281 | 15% |
| Test | 281 | 15% |
| **Total** | **1,873** | **100%** |

The splits were checked to ensure there was no overlap.

### Manual Test Set

A separate manual test set contains 30 English examples written by the team:

- 10 Complaints.
- 10 Contracts.
- 10 Service Requests.

These examples were not used for model training or tuning and were kept separate for evaluation.

## Models

Two NLP approaches were implemented and evaluated.

### 1. TF-IDF + Naive Bayes (Baseline)

A classical Machine Learning approach used as a lightweight baseline.

- **TF-IDF:** Converts text into numerical feature vectors based on word importance.
- **Naive Bayes:** Uses probabilistic classification to predict the document category.

This model provides an efficient benchmark for comparison with Transformer-based approaches.

### 2. DistilBERT

A Transformer-based language model fine-tuned specifically for document classification.

- **Pretrained Model:** `distilbert-base-uncased`
- **Framework:** PyTorch and Hugging Face Transformers.
- **Fine-tuning:** Performed using the training dataset.
- **Maximum Input Length:** 128 tokens.
- **Model Weights:** Hosted on Hugging Face.

[Access the Fine-Tuned DistilBERT Model](https://huggingface.co/yasmynaltrby/distilbert-document-routing)

### Model Selection

The Streamlit application allows users to select the classification model through the sidebar.

DistilBERT is used when the required dependencies are installed and the model loads successfully. Otherwise, the application can fall back to the classical baseline.

## Model Evaluation & Results

Both models were evaluated using the held-out test set and a separate manual test set.

The following results represent the final Version 2 evaluation.

| Evaluation Metric | TF-IDF + Naive Bayes | DistilBERT |
|---|---:|---:|
| Test Accuracy | 0.993 | 0.996 |
| Test Macro F1 | 0.993 | 0.997 |
| Manual Test Accuracy | 0.933 | 0.900 |
| Manual Test Macro F1 | 0.933 | 0.898 |
| Model Size | 0.45 MB | 267.8 MB |

### Results Analysis

- Both models achieved excellent performance on the held-out test set.
- DistilBERT achieved slightly higher test accuracy and macro F1.
- TF-IDF + Naive Bayes performed better on the manual test set while maintaining a significantly smaller model size.
- DistilBERT provides a Transformer-based alternative, while the baseline offers a lightweight solution.

### Error Analysis & Dataset Improvement

In Version 1, both models achieved very high test scores but performed less effectively on the manual test set, particularly on Service Requests.

Error analysis revealed that the Service Request training data covered a relatively narrow range of topics.

To address this issue, the team expanded and improved the Service Request dataset and retrained both models using the same settings.

Version 2 showed a clear improvement in manual evaluation.

**Evaluation Note:** The manual test set contains only 30 examples, meaning each prediction changes accuracy by approximately 3.33 percentage points. Additionally, the Version 2 manual examples were written after analyzing Version 1 errors. Therefore, these results indicate improvement but should not be considered independent proof of generalization.

## Known Limitations

- Each document category is primarily represented by a single data source, which may cause models to learn source-specific writing patterns.
- The held-out test split may be easier than real-world documents.
- Service Requests may contain topics that are not sufficiently represented in the training data.
- Very short inputs may produce lower confidence scores.
- DistilBERT has a maximum input length of 128 tokens per chunk.
- Scanned PDFs are not supported because OCR is not implemented.

The system is designed as a decision-support tool rather than a complete replacement for human review.

## Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/eimmmo/Document-Classification-Routing.git
cd Document-Classification-Routing
```

### 2. Create a Virtual Environment

**Windows:**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the Dataset

The dataset files are shared through Google Drive and are not tracked by Git.

Place the following files inside the local `data/` directory:

```text
data/
├── train.csv
├── val.csv
├── test.csv
└── manual_test.csv
```

Each CSV file must contain:

- `text`
- `label`
- `source`

The label names must match exactly:

- `Complaint`
- `Contract`
- `Service Request`

### 5. Install DistilBERT Dependencies

To enable the Transformer-based model:

```bash
pip install -r requirements-distilbert.txt
```

The model weights are downloaded from Hugging Face when the model is first loaded.

## Running the Application

Launch the Streamlit demo locally:

```bash
streamlit run app/streamlit_app.py
```

## Training & Evaluation

To retrain the baseline model:

```bash
python -m src.train_baseline
```

To evaluate the model on the manual test set:

```bash
python -m src.eval_manual --csv data/manual_test.csv
```

To run the project tests:

```bash
python -m pytest
```

## Experiment Tracking

Experiments are tracked using **MLflow** under the experiment name `doc-router`.

MLflow was used to compare baseline configurations and track their performance.

### MLflow Experiment Runs

The following screenshot shows the recorded experiment runs and their evaluation metrics.

![MLflow Runs](docs/mlflow_runs.png)

### MLflow Model Comparison

The comparison view illustrates the performance differences between the evaluated baseline configurations.

![MLflow Model Comparison](docs/mlflow_compare.png)

**Note:** The MLflow screenshots document earlier baseline experiments and should be interpreted as experiment history, not as a replacement for the final Version 2 evaluation results presented above.

To launch the MLflow interface locally:

```bash
mlflow ui
```

## Project Structure

```text
Document-Classification-Routing/
│
├── api/                 # API serving code
├── app/                 # Streamlit demo application
├── assets/              # Project infographic and visual assets
├── configs/             # Routing thresholds and department mapping
├── data/                # Local datasets (not tracked by Git)
├── docs/                # Architecture, MLflow screenshots and reports
├── models/              # Trained baseline model
├── notebooks/           # EDA, DistilBERT training and evaluation
├── results/             # Evaluation and error-analysis results
├── src/                 # Preprocessing, models, chunking and routing
├── tests/               # Unit tests
│
├── MODEL_LINK.md
├── requirements.txt
└── README.md
```

## Deployment

The application is deployed on **Streamlit Community Cloud**.

- **Platform:** Streamlit Community Cloud
- **Branch:** `main`
- **Entry Point:** `app/streamlit_app.py`
- **Dependencies:** `app/requirements.txt`

The baseline model is available as a lightweight fallback. DistilBERT requires additional PyTorch and Transformers dependencies and sufficient deployment resources.

**Live Application:** [Open Doc-Router Demo](https://doc-router.streamlit.app/)

## Future Work

- **More Diverse Training Data:** Collect and generate more varied examples for all categories, especially Service Requests.
- **Contract Language Diversity:** Include contracts written in plain and less formal language.
- **Subcategory Classification:** Identify more specific types within Complaints, Contracts, and Service Requests.
- **Instruction-Tuned LLMs:** Explore stronger language models using zero-shot or few-shot classification.
- **OCR Integration:** Support scanned PDFs and image-based documents.
- **Advanced Document Chunking:** Split long documents based on paragraphs and semantic sections instead of a fixed number of words.
- **Improved Confidence Calibration:** Make confidence scores more reliable for real-world routing decisions.

## Team Contributions

| Team Member | Responsibilities |
|---|---|
| Rawan | Data Sources, Evaluation & Error Analysis |
| Eman | Routing Layer, MLOps & System Architecture |
| Malak | Classical NLP Baseline & Demo Interface |
| Yassmeen | Data Integration & DistilBERT Model Development |

## Project Documentation

Additional project materials are available in the `docs/` directory.

- [System Architecture](docs/architecture.png)
- [MLflow Experiment Runs](docs/mlflow_runs.png)
- [MLflow Model Comparison](docs/mlflow_compare.png)
- Advanced NLP Model Report (to be linked after final upload).
- Project Presentation (to be linked after final upload).

---

**Project:** Document Classification & Routing System (Doc-Router)  
**Domain:** Natural Language Processing (NLP)  
**Objective:** Automated Document Classification and Intelligent Department Routing


## Team Members

- **Rawan:** Data Sources, Evaluation & Error Analysis
- **Eman:** Routing Layer, MLOps & System Architecture
- **Malak:** Classical NLP Baseline & Demo Interface
- **Yassmeen:** Data Integration & DistilBERT Model Development