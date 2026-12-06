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

from src.predict import _load, _model_path, predict  # noqa: E402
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

SAMPLES = {
    "Contract": (
        "The landlord agrees to grant access to the residential property for the period of "
        "time set out in the lease agreement. The tenant agrees to maintain the property in "
        "good condition and to pay all bills related to utilities. Each party needs to give "
        "thirty days notice in writing before ending the agreement."
    ),
    "Complaint": (
        "I have paid the bank earlier than the due date but received a late payment fee "
        "anyway. I contacted the customer support and showed them the payment proof but they "
        "cannot explain me why the payment wasn't registered on time and don't want to "
        "remove the additional charge."
    ),
    "Service Request": (
        "I have forgotten my company portal password. Despite attempting to reissue a "
        "password reset link, I am not receiving any email (neither in my inbox or spam), so "
        "I need my account to be reactivated at the very latest today as I am unable to "
        "access work files."
    ),
}


def set_sample(name: str) -> None:
    st.session_state["doc_text"] = SAMPLES[name]


def class_probabilities(text: str) -> dict:
    """Probability of every class, highest first."""
    pipe = _load(str(_model_path()))
    proba = pipe.predict_proba([text])[0]
    ranked = sorted(zip(pipe.classes_, proba), key=lambda x: x[1], reverse=True)
    return {str(label): float(p) for label, p in ranked}


st.set_page_config(page_title="Document Router", page_icon="📄")
st.markdown(CSS, unsafe_allow_html=True)
config = load_config()

with st.sidebar:
    st.header("About")
    st.write(
        "Classifies an English document (Complaint, Contract or Service Request) "
        "and suggests the department that should receive it."
    )
    st.markdown("**Pipeline:** text cleaning, TF-IDF features, Logistic Regression, routing rules.")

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
st.caption("Paste an English document or upload a .txt file to get its type and suggested department.")

if not WORDNET_OK:
    st.warning("WordNet could not be loaded, so lemmatization is off and results may differ from training.")

st.markdown('<div class="step">Step 1 · Choose an example or add your own text</div>', unsafe_allow_html=True)
cols = st.columns(len(SAMPLES))
for col, name in zip(cols, SAMPLES):
    col.button(name, on_click=set_sample, args=(name,), use_container_width=True)

tab_text, tab_file = st.tabs(["Paste text", "Upload .txt file"])
text = ""
with tab_text:
    text = st.text_area("Document text", height=220, key="doc_text")
with tab_file:
    up = st.file_uploader("Text file", type=["txt"])
    if up is not None:
        text = up.read().decode("utf-8", errors="ignore")
        st.text_area("Content", text, height=180, disabled=True)

st.markdown('<div class="step">Step 2 · Classify</div>', unsafe_allow_html=True)
if st.button("Classify document", type="primary", use_container_width=True):
    n_words = len(text.split())
    if n_words == 0:
        st.warning("No text provided.")
    else:
        if n_words < 10:
            st.info("The text is shorter than 10 words, so the result may be inaccurate.")
        try:
            label, conf = predict(text)
            result = route(label, conf, config, text=text)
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

            probs = class_probabilities(text)
            st.markdown("**How sure is the model about each type?**")
            st.bar_chart(pd.Series(probs, name="Probability"), color="#4C78A8", horizontal=True)
            if result["action"] != "auto_route":
                second = next(((k, v) for k, v in probs.items() if k != label), None)
                if second:
                    st.info(f"Second most likely type: **{second[0]}** ({second[1]:.0%}). Worth checking if the first answer looks wrong.")

            st.caption("Source: Local model")
            with st.expander("JSON"):
                st.json(result)
        except FileNotFoundError as e:
            st.error(str(e))
        except Exception as e:
            st.error(f"An error occurred: {e}")