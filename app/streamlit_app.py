import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import nltk
import pandas as pd
import streamlit as st


@st.cache_resource
def ensure_wordnet() -> bool:
    """Make sure wordnet is available so lemmatization matches training.

    Must run before the first prediction: the lemmatizer is cached on first use.
    """
    try:
        nltk.data.find("corpora/wordnet")
        return True
    except LookupError:
        try:
            return bool(nltk.download("wordnet", quiet=True))
        except Exception:
            return False


WORDNET_OK = ensure_wordnet()

from src.pdf_utils import extract_pdf_text  # noqa: E402
from src.predict import BASELINE, DISTILBERT, MODELS, distilbert_available, predict_long  # noqa: E402
from src.routing import load_config, route  # noqa: E402

ACTION_STYLE = {
    "auto_route": (
        "Auto-routed", "success",
        "Confidence is high, so the document can be sent to the department automatically.",
    ),
    "needs_review": (
        "Needs review", "warning",
        "Confidence is medium. Please have a person check the type before routing.",
    ),
    "manual": (
        "Manual review", "error",
        "Confidence is low. A person should classify and route this document.",
    ),
}

CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 820px;}
div[data-testid="stMetric"] {
    background: rgba(128,128,128,0.08);
    border: 1px solid rgba(128,128,128,0.25);
    border-radius: 12px;
    padding: 0.8rem 1rem;
}
div[data-testid="stMetricLabel"] {opacity: 0.7;}
.stButton > button {border-radius: 10px; font-weight: 600;}
.step {font-size: 0.85rem; font-weight: 700; letter-spacing: .04em;
        text-transform: uppercase; opacity: .6; margin: 1.2rem 0 .3rem;}
</style>
"""

MAX_WORDS = 20000

SAMPLES = {
    "Contract": (
        "This Agreement shall be governed by and construed in accordance with the laws of "
        "the State of New York. Either party may terminate this Agreement upon thirty days "
        "prior written notice to the other party. The Licensee shall not assign or transfer "
        "any rights under this Agreement without the prior written consent of the Licensor."
    ),
    "Complaint": (
        "I am writing to dispute an incorrect charge on my credit card account. I notified "
        "the bank several times and sent proof of the error, but the charge is still on my "
        "statement and I keep receiving late fee notices. Nobody has been able to explain "
        "why this was not corrected."
    ),
    "Service Request": (
        "Looking into API integration services and project management tools. Would "
        "appreciate detailed documentation to integrate the API with project management "
        "tools. Interested in learning about available endpoints, request formats, and "
        "authentication methods. Also, would be very helpful to receive code examples and "
        "SDKs for popular programming languages. This information will assist us in better "
        "leveraging the API to enhance our project management."
    ),
}

def set_sample(name: str) -> None:
    st.session_state["doc_text"] = SAMPLES[name]


st.set_page_config(page_title="Document Router", page_icon="📄")
st.markdown(CSS, unsafe_allow_html=True)
config = load_config()

with st.sidebar:
    st.header("About")
    st.write(
        "Classifies an English document (Complaint, Contract or Service Request) "
        "and suggests the department that should receive it."
    )
    available = [DISTILBERT, BASELINE] if distilbert_available() else [BASELINE]
    model_choice = st.selectbox(
        "Model", available, format_func=lambda k: MODELS[k],
        help="DistilBERT is the main model. The baseline is faster and lighter.",
    )
    if DISTILBERT not in available:
        st.caption("DistilBERT needs torch and transformers, which are not installed here, "
                    "so the baseline is used.")
    st.markdown(
        "**Pipeline:** "
        + ("text cleaning, DistilBERT, " if model_choice == DISTILBERT
        else "text cleaning, TF-IDF features, Logistic Regression, ")
        + "routing rules. Long documents are split into chunks of about 60 words, each chunk "
        "is classified, and the type is decided by majority vote."
    )

    st.subheader("Routing")
    st.table(pd.DataFrame(
        {"Department": list(config["routes"].values())},
        index=pd.Index(list(config["routes"].keys()), name="Document type"),
    ))
    t = config["thresholds"]
    st.markdown(
        f"- **Auto-routed:** confidence of {t['auto_route']:.0%} or more\n"
        f"- **Needs review:** {t['needs_review']:.0%} to {t['auto_route']:.0%}\n"
        f"- **Manual review:** below {t['needs_review']:.0%}"
    )
    esc = config.get("escalation") or {}
    if esc.get("keywords"):
        st.markdown(
            f"**Escalation:** documents containing {', '.join(esc['keywords'])} are marked "
            f"high priority and sent to {esc.get('department', 'Escalation')}."
        )

    st.subheader("Known limitations")
    st.info(
        "On a small hand-written test set the model performs much worse than on the "
        "held-out split, especially for Service Requests, which are often mistaken for "
        "Complaints. Treat results that are not auto-routed as suggestions for a person to check."
    )

st.title("📄 Document Classification & Routing")
st.caption("Paste an English document or upload a .txt or .pdf file to get its type and suggested department.")

if not WORDNET_OK:
    st.warning("WordNet could not be loaded, so lemmatization is off and results may differ from training.")

st.markdown('<div class="step">Step 1 · Choose an example or add your own text</div>', unsafe_allow_html=True)
cols = st.columns(len(SAMPLES))
for col, name in zip(cols, SAMPLES):
    col.button(name, on_click=set_sample, args=(name,), use_container_width=True)

tab_text, tab_file = st.tabs(["Paste text", "Upload .txt or .pdf file"])
text = ""
with tab_text:
    text = st.text_area("Document text", height=220, key="doc_text")
with tab_file:
    up = st.file_uploader("Text or PDF file", type=["txt", "pdf"])
    if up is not None:
        try:
            if up.name.lower().endswith(".pdf"):
                text, n_pages = extract_pdf_text(up)
                st.success(f"Read {n_pages} page(s), {len(text.split()):,} words.")
            else:
                text = up.read().decode("utf-8", errors="ignore")
            with st.expander("Extracted text"):
                st.text_area("Content", text[:5000], height=180, disabled=True)
        except ValueError as e:
            st.error(str(e))

st.markdown('<div class="step">Step 2 · Classify</div>', unsafe_allow_html=True)
if st.button("Classify document", type="primary", use_container_width=True):
    n_words = len(text.split())
    if n_words == 0:
        st.warning("No text provided.")
    else:
        if n_words < 10:
            st.info("The text is shorter than 10 words, so the result may be inaccurate.")
        if n_words > MAX_WORDS:
            text = " ".join(text.split()[:MAX_WORDS])
            st.info(f"The document is very long, so only the first {MAX_WORDS:,} words are used.")
        try:
            used = model_choice
            try:
                with st.spinner("Running the model (the first run loads it and can take a minute)..."):
                    res = predict_long(text, model=used)
            except Exception as e:
                if used != DISTILBERT:
                    raise
                st.warning(f"DistilBERT could not run ({e}). The baseline model was used instead.")
                used = BASELINE
                res = predict_long(text, model=used)
            label, conf = res["label"], res["confidence"]
            n_chunks = len(res["chunks"])
            result = route(label, conf, config, text=text)
            result["model"] = MODELS[used]
            if n_chunks > 1:
                result["n_chunks"] = n_chunks
                result["agreement"] = round(res["agreement"], 4)
            title, kind, explanation = ACTION_STYLE[result["action"]]
            st.markdown('<div class="step">Result</div>', unsafe_allow_html=True)
            getattr(st, kind)(f"**{title}**: {explanation}")
            if result.get("priority") == "high":
                st.error(
                    f"**High priority:** found {', '.join(result['escalation_keywords'])}. "
                    f"Sent to {result['route_to']} instead of {result['base_route_to']}."
                )
            c1, c2, c3 = st.columns(3)
            c1.metric("Document type", result["document_type"])
            c2.metric("Confidence", f"{result['confidence']:.0%}")
            c3.metric("Send to", result["route_to"])
            st.progress(min(max(result["confidence"], 0.0), 1.0))

            probs = dict(sorted(res["mean_probabilities"].items(), key=lambda x: x[1], reverse=True))
            st.markdown("**How sure is the model about each type?**")
            st.bar_chart(pd.Series(probs, name="Probability"), color="#4C78A8", horizontal=True)
            if result["action"] != "auto_route":
                second = next(((k, v) for k, v in probs.items() if k != label), None)
                if second:
                    st.info(f"Second most likely type: **{second[0]}** ({second[1]:.0%}). Worth checking if the first answer looks wrong.")

            if n_chunks > 1:
                votes = ", ".join(f"{k} {v}" for k, v in res["votes"].items() if v)
                st.markdown(f"**Chunks:** the document was split into {n_chunks} chunks. Votes: {votes}.")
                if res["agreement"] < 1:
                    st.warning(
                        f"The chunks do not all agree ({res['agreement']:.0%} voted {label}), "
                        "so the confidence is lower. The document may mix several types."
                    )
                with st.expander("See every chunk"):
                    st.dataframe(
                        pd.DataFrame({
                            "Chunk": range(1, n_chunks + 1),
                            "Words": [len(c["text"].split()) for c in res["chunks"]],
                            "Type": [c["label"] for c in res["chunks"]],
                            "Confidence": [f"{c['confidence']:.0%}" for c in res["chunks"]],
                            "Starts with": [c["text"][:80] + "..." for c in res["chunks"]],
                        }),
                        hide_index=True,
                        use_container_width=True,
                    )

            st.caption(f"Model: {MODELS[used]}")
            with st.expander("JSON"):
                st.json(result)
        except FileNotFoundError as e:
            st.error(str(e))
        except Exception as e:
            st.error(f"An error occurred: {e}")