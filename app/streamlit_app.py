import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import requests
import streamlit as st

from src.routing import load_config, route

ACTION_STYLE = {
    "auto_route": ("Auto-routed", "success"),
    "needs_review": ("Needs review", "warning"),
    "manual": ("Manual review", "error"),
}


def classify_remote(text: str):
    url = os.environ["AZURE_ENDPOINT_URL"]
    key = os.environ.get("AZURE_ENDPOINT_KEY", "")
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    r = requests.post(url, json={"text": text}, headers=headers, timeout=30)
    r.raise_for_status()
    data = r.json()
    if isinstance(data, str):
        data = json.loads(data)
    return data["label"], float(data["confidence"])


def classify_local(text: str):
    from src.predict import predict
    return predict(text)


def classify(text: str):
    if os.environ.get("AZURE_ENDPOINT_URL"):
        return classify_remote(text), "Azure endpoint"
    return classify_local(text), "Local model"


st.set_page_config(page_title="Document Router", page_icon="📄")
st.title("📄 Document Classification & Routing")
st.caption("Paste an English document or upload a .txt file to get its type and suggested department.")

tab_text, tab_file = st.tabs(["Paste text", "Upload .txt file"])
text = ""
with tab_text:
    text = st.text_area("Document text", height=220)
with tab_file:
    up = st.file_uploader("Text file", type=["txt"])
    if up is not None:
        text = up.read().decode("utf-8", errors="ignore")
        st.text_area("Content", text, height=180, disabled=True)

if st.button("Classify", type="primary"):
    n_words = len(text.split())
    if n_words == 0:
        st.warning("No text provided.")
    else:
        if n_words < 10:
            st.info("The text is shorter than 10 words, so the result may be inaccurate.")
        try:
            (label, conf), backend = classify(text)
            result = route(label, conf, load_config())
            title, kind = ACTION_STYLE[result["action"]]
            getattr(st, kind)(title)
            c1, c2, c3 = st.columns(3)
            c1.metric("Document type", result["document_type"])
            c2.metric("Confidence", f"{result['confidence']:.0%}")
            c3.metric("Department", result["route_to"])
            st.progress(min(max(result["confidence"], 0.0), 1.0))
            st.caption(f"Source: {backend}")
            with st.expander("JSON"):
                st.json(result)
        except FileNotFoundError as e:
            st.error(str(e))
        except Exception as e:
            st.error(f"An error occurred: {e}")
