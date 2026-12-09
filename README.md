Document Classification & Routing (doc-router)

An NLP system that reads the text of an incoming document, identifies its type and suggests the department that should receive it.

What it does
Document type	Department	Data source
Complaint	Customer Service	CFPB consumer complaints
Contract	Legal	CUAD
Service Request	IT / Operations	Support tickets (Tobi-Bueck/customer-support-tickets on Hugging Face)

For each document the system returns:

document_type: the predicted class
confidence: the model's confidence in that class
route_to: the suggested department
action: route_auto (high confidence), review_needed (medium) or manual (low)

The confidence thresholds are set in configs/.

Results

The final data (version 2) has 1,873 documents. The split is stratified with seed 42 (70/15/15): train 1,311, validation 281, test 281. A separate manual test set of 30 examples (10 per class) was written by the team and never used for training or tuning.

Model	Test accuracy	Test macro F1	Manual test accuracy	Manual test macro F1	Size
TF-IDF + Naive Bayes	0.993	0.993	0.933	0.933	0.45 MB
DistilBERT	0.996	0.997	0.900	0.898	267.8 MB
In the first version of the data, both models scored almost perfectly on the test set but only 0.60 (baseline) and 0.77 (DistilBERT) on the manual test, with nearly all errors in Service Request. The cause was the narrow range of topics in our Service Request tickets. We rebuilt that part of the data and retrained both models with the same settings.
The manual test is small (each document moves accuracy by 3.3 points), and the version 2 Service Request examples were written after we studied the version 1 errors. Read the manual numbers as a clear improvement, not as independent proof of generalisation.
Full details are in the Advanced NLP Model report.
Models
Baseline: TF-IDF with Naive Bayes (classical NLP).
DistilBERT: distilbert-base-uncased, fine-tuned on the training set. The weights are on Hugging Face: yasmynaltrby/distilbert-document-routing. The training and evaluation notebook is in notebooks/.
python
from transformers import pipeline

clf = pipeline("text-classification", model="yasmynaltrby/distilbert-document-routing")
print(clf("I have forgotten my password and the reset link has expired."))

Models were trained on texts of 30 to 70 words, and the maximum input length is 128 tokens. Very short inputs get lower confidence.

Repository structure
Folder	Content
api/, app/	Serving code and the Streamlit demo
configs/	Routing configuration (thresholds and department mapping)
src/	Preprocessing, models and the routing layer
notebooks/	EDA and DistilBERT training and evaluation
tests/	Tests for the routing layer (pytest)
data/	Local data folder (not tracked by Git)
Setup and run
bash
python -m venv .venv
source .venv/bin/activate      # on Windows: .venv\Scripts\activate
pip install -r requirements.txt

Run the demo:

bash
streamlit run app/streamlit_app.py

Run the tests:

bash
pytest
Data

The data files are not in the repository (/data/ is in .gitignore). The team shares them on Google Drive. Put them in data/:

train.csv, val.csv, test.csv and manual_test.csv
columns: text, label, source
label names exactly: Complaint, Contract, Service Request
Experiment tracking

Experiments are logged in MLflow, in the experiment doc-router:

bash
mlflow ui
Working rules
Each person works on her own branch.
Every change goes through a Pull Request, reviewed by another person before merging.
No keys or passwords in the code.
Future work
Generate more varied training data for every class, including contracts in plain language.
Classify into subclasses inside each document type (for example the kind of complaint, contract or IT request).
Try a stronger model, such as an instruction-tuned LLM.
Split long documents into chunks and combine the predictions by majority voting.
Team
Rawan: data sources, evaluation and error analysis
Eman: routing layer, MLOps and architecture
Malak: classical NLP baseline and the demo interface
Yassmeen: data integration and the DistilBERT model
