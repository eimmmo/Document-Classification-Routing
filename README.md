# Document Classification & Routing System (Doc-Router)

An NLP-based system that automatically classifies incoming documents and recommends the appropriate department for handling them.

The system analyzes document text, predicts its document type, estimates the prediction confidence, and suggests whether the document can be automatically routed or requires human review.

## Project Overview

Doc-Router is designed to simplify document management by automating document classification and routing.

It supports three main document categories:

| Document Type | Target Department | Data Source |
|---|---|---|
| Complaint | Customer Service | CFPB Consumer Complaints |
| Contract | Legal | CUAD |
| Service Request | IT / Operations | [Customer Support Tickets](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) |

## Project Visual Overview

The following infographic illustrates the Doc-Router system, its workflow, and main functionalities.

![Doc-Router Infographic](assets/Document%20Classification%20%26%20Routing%20-%20Infographic%20-%20slide%201%20%281%29.png)

## Key Features

- **Document Classification:** Identifies whether an incoming document is a Complaint, Contract, or Service Request.
- **Confidence Scoring:** Provides a confidence score for each prediction.
- **Intelligent Routing:** Recommends the department responsible for handling the document.
- **Confidence-Based Decisions:** Determines whether a document can be automatically routed or requires human intervention.
- **Two NLP Approaches:** Implements both a classical machine learning baseline and a fine-tuned Transformer model.

## System Output

For each incoming document, the system returns:

| Field | Description |
|---|---|
| `document_type` | Predicted document category |
| `confidence` | Model confidence score |
| `route_to` | Recommended destination department |
| `action` | Recommended routing action |

### Routing Actions

The system uses configurable confidence thresholds stored in the `configs/` directory.

- `route_auto`: High-confidence predictions that can be automatically routed.
- `review_needed`: Medium-confidence predictions that require human review.
- `manual`: Low-confidence predictions that require manual classification and routing.

## Dataset

The final dataset (Version 2) contains **1,873 documents** across three categories.

### Dataset Distribution

The data was split using stratified sampling with a random seed of 42.

| Dataset | Number of Documents |
|---|---:|
| Training | 1,311 |
| Validation | 281 |
| Test | 281 |
| **Total** | **1,873** |

The split follows a 70/15/15 ratio.

### Manual Test Set

A separate manual test set contains 30 team-written examples:

- 10 Complaints
- 10 Contracts
- 10 Service Requests

These examples were not used for model training.

**Important Evaluation Note:**

During Version 1 evaluation, both models achieved very high test scores but performed less effectively on the manual test set, particularly on Service Requests.

Error analysis revealed that the Service Request training data covered a relatively narrow range of topics.

To address this issue, the team expanded and improved the Service Request data and retrained both models using the same settings.

Version 2 showed a clear improvement in manual evaluation. However, the manual test set is relatively small, and its examples were written after analyzing Version 1 errors. Therefore, these results should be interpreted as evidence of improvement rather than independent proof of generalization.

## Models

Two approaches were implemented and evaluated.

### 1. TF-IDF + Naive Bayes (Baseline)

A classical NLP and machine learning approach.

- **TF-IDF:** Converts text into numerical feature vectors based on word importance.
- **Naive Bayes:** Uses probabilistic classification to predict the document category.

This model provides a lightweight and efficient baseline for comparison.

### 2. DistilBERT

A Transformer-based language model fine-tuned for document classification.

- **Pretrained Model:** `distilbert-base-uncased`
- **Framework:** Hugging Face Transformers
- **Fine-tuning:** Performed using the training dataset.
- **Maximum Input Length:** 128 tokens.

The trained model is available on Hugging Face:

[DistilBERT – Document Routing Model](https://huggingface.co/yasmynaltrby/distilbert-document-routing)

## Model Evaluation

The following table presents the Version 2 evaluation results.

| Model | Test Accuracy | Test Macro F1 | Manual Accuracy | Manual Macro F1 | Model Size |
|---|---:|---:|---:|---:|---:|
| TF-IDF + Naive Bayes | 0.993 | 0.993 | 0.933 | 0.933 | 0.45 MB |
| DistilBERT | 0.996 | 0.997 | 0.900 | 0.898 | 267.8 MB |

### Results Analysis

- Both models achieved excellent performance on the held-out test set.
- DistilBERT achieved slightly higher test accuracy and macro F1.
- TF-IDF + Naive Bayes achieved better results on the manual test set while maintaining a significantly smaller model size.
- The baseline is more lightweight, whereas DistilBERT provides a Transformer-based approach to understanding document text.

The manual test set contains only 30 examples, meaning each prediction changes accuracy by approximately 3.33 percentage points. Its results should therefore be interpreted cautiously.

## Model Usage

You can use the fine-tuned DistilBERT model directly through the Hugging Face Transformers pipeline.

```python
from transformers import pipeline

classifier = pipeline(
    "text-classification",
    model="yasmynaltrby/distilbert-document-routing"
)

result = classifier(
    "I have forgotten my password and the reset link has expired."
)

print(result)
```

**Input Considerations:**

- The models were trained on documents containing approximately 30–70 words.
- The maximum input length for DistilBERT is 128 tokens.
- Very short inputs may produce lower confidence scores.

## Repository Structure

```text
doc-router/
│
├── api/                  # API serving code
├── app/                  # Streamlit demo application
├── configs/              # Routing thresholds and department mapping
├── src/                  # Preprocessing, models, and routing logic
├── notebooks/             # EDA, training, and evaluation notebooks
├── tests/                 # Routing layer tests (pytest)
├── data/                  # Local datasets (not tracked by Git)
├── requirements.txt
└── README.md
```

## Installation & Setup

### 1. Clone the Repository

```bash
git clone <repository-url>
cd doc-router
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

The dataset files are not included in the repository because the `data/` directory is excluded through `.gitignore`.

The team shares the files through Google Drive.

Download and place the following files inside the `data/` directory:

```text
data/
├── train.csv
├── val.csv
├── test.csv
└── manual_test.csv
```

Each CSV file must contain the following columns:

- `text`
- `label`
- `source`

The label names must match exactly:

- `Complaint`
- `Contract`
- `Service Request`

## Running the Application

Launch the Streamlit demo:

```bash
streamlit run app/streamlit_app.py
```

## Running Tests

Run the routing layer tests using pytest:

```bash
pytest
```

## Experiment Tracking

Experiments are tracked using **MLflow** under the experiment name:

`doc-router`

Launch the MLflow interface:

```bash
mlflow ui
```

Then open the local MLflow tracking interface in your browser.

## Team Contributions

| Team Member | Responsibilities |
|---|---|
| Rawan | Data sources, evaluation, and error analysis |
| Eman | Routing layer, MLOps, and system architecture |
| Malak | Classical NLP baseline and demo interface |
| Yassmeen | Data integration and DistilBERT model development |

## Future Work

Potential improvements include:

- Expanding the training dataset with more diverse examples across all document categories.
- Including contracts written in plain and less formal language.
- Introducing subclass classification within each document category.
- Exploring stronger models, including instruction-tuned Large Language Models (LLMs).
- Supporting long documents through text chunking and prediction aggregation using majority voting.
- Improving the model's ability to handle short and ambiguous inputs.

## Technologies Used

- Python
- Pandas & NumPy
- Scikit-learn
- PyTorch
- Hugging Face Transformers
- DistilBERT
- Streamlit
- MLflow
- Pytest

---

**Project:** Document Classification & Routing System (Doc-Router)  
**Domain:** Natural Language Processing (NLP)  
**Objective:** Automated Document Classification and Intelligent Department Routing
