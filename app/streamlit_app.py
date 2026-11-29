"""Streamlit UI (Malak): لصق نص أو رفع ملف txt -> نوع + ثقة + قسم + إجراء.

التشغيل:  streamlit run app/streamlit_app.py

الـ backend:
  - لو AZURE_ENDPOINT_URL متحدد (environment variable) بيكلم الـ endpoint
    ومعاه AZURE_ENDPOINT_KEY. غير كده بيستخدم الموديل المحلي.
  - مفيش مفاتيح أو روابط في الكود.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import requests
import streamlit as st

from src.routing import load_config, route

ACTION_STYLE = {
    "auto_route": ("✅ توجيه تلقائي", "success"),
    "needs_review": ("🟡 يحتاج مراجعة", "warning"),
    "manual": ("🔴 مراجعة يدوية", "error"),
}


def classify_remote(text: str):
    """بيكلم Azure ML endpoint. شكل الطلب/الرد لازم يتطابق مع score.py بتاع إيمان."""
    url = os.environ["AZURE_ENDPOINT_URL"]
    key = os.environ.get("AZURE_ENDPOINT_KEY", "")
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    r = requests.post(url, json={"text": text}, headers=headers, timeout=30)
    r.raise_for_status()
    data = r.json()
    if isinstance(data, str):  # بعض الـ endpoints بترجّع JSON كنص
        import json
        data = json.loads(data)
    return data["label"], float(data["confidence"])


def classify_local(text: str):
    from src.predict import predict
    return predict(text)


def classify(text: str):
    if os.environ.get("AZURE_ENDPOINT_URL"):
        return classify_remote(text), "Azure endpoint"
    return classify_local(text), "موديل محلي"


st.set_page_config(page_title="Document Router", page_icon="📄")
st.title("📄 Document Classification & Routing")
st.caption("الصقي نص مستند (إنجليزي) أو ارفعي ملف txt، والنظام هيقترح النوع والقسم.")

tab_text, tab_file = st.tabs(["لصق نص", "رفع ملف txt"])
text = ""
with tab_text:
    text = st.text_area("نص المستند", height=220)
with tab_file:
    up = st.file_uploader("ملف txt", type=["txt"])
    if up is not None:
        text = up.read().decode("utf-8", errors="ignore")
        st.text_area("المحتوى", text, height=180, disabled=True)

if st.button("صنّف", type="primary"):
    n_words = len(text.split())
    if n_words == 0:
        st.warning("مفيش نص.")
    else:
        if n_words < 10:
            st.info("النص قصير (أقل من 10 كلمات)، النتيجة ممكن تبقى مش دقيقة.")
        try:
            (label, conf), backend = classify(text)
            result = route(label, conf, load_config())
            title, kind = ACTION_STYLE[result["action"]]
            getattr(st, kind)(title)
            c1, c2, c3 = st.columns(3)
            c1.metric("النوع", result["document_type"])
            c2.metric("الثقة", f"{result['confidence']:.0%}")
            c3.metric("القسم", result["route_to"])
            st.progress(min(max(result["confidence"], 0.0), 1.0))
            st.caption(f"المصدر: {backend}")
            with st.expander("JSON"):
                st.json(result)
        except FileNotFoundError as e:
            st.error(str(e))
        except Exception as e:
            st.error(f"حصل خطأ: {e}")
