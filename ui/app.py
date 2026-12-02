"""Streamlit UI — thin HTTP client over the FastAPI backend.

Configured entirely by the ``PRISM_API_URL`` env var (default
``http://localhost:8000``) so docker-compose can point it at the ``api``
service without code changes. No pipeline imports here on purpose: the UI
container doesn't need model weights or Chroma access, only ``requests``.
"""
from __future__ import annotations

import os
from pathlib import Path

import requests
import streamlit as st

API_URL = os.environ.get("PRISM_API_URL", "http://localhost:8000")

st.set_page_config(page_title="Prism", layout="wide")
st.title("Prism — Multimodal RAG")

with st.sidebar:
    st.header("Config")
    api_url = st.text_input("API URL", value=API_URL)
    backend = st.selectbox("Backend", options=["stub", "openai", "anthropic"], index=0)
    k_final = st.slider("k_final (reranked chunks)", min_value=1, max_value=20, value=5)
    st.divider()
    st.caption("Retrieval levers")
    mode = st.selectbox("Retrieval mode", options=["hybrid", "dense", "sparse"], index=0)
    rrf_k = st.number_input(
        "RRF k (hybrid only)",
        min_value=10, max_value=200, value=60, step=10,
        disabled=(mode != "hybrid"),
    )
    use_reranker = st.checkbox("Use cross-encoder reranker", value=True)
    st.divider()
    try:
        h = requests.get(f"{api_url}/health", timeout=3).json()
        st.success(
            f"API up · backend={h.get('backend')} · "
            f"collection={h.get('collection')} · indexed={h.get('n_indexed', 0)}"
        )
    except Exception as e:
        st.error(f"API unreachable: {e}")

st.subheader("1. Ingest a PDF")
upload = st.file_uploader("Choose a PDF", type=["pdf"])
if upload is not None and st.button("Ingest"):
    with st.spinner(f"Ingesting {upload.name}…"):
        try:
            r = requests.post(
                f"{api_url}/ingest",
                files={"file": (upload.name, upload.getvalue(), "application/pdf")},
                timeout=600,
            )
            r.raise_for_status()
            body = r.json()
            st.success(
                f"Indexed {body['fresh']} new chunks, "
                f"{body['already']} already present."
            )
        except Exception as e:
            st.error(f"Ingest failed: {e}")

st.subheader("2. Ask a question")
question = st.text_area("Question", value="", height=100)
if st.button("Ask", disabled=not question.strip()):
    with st.spinner("Retrieving + generating…"):
        try:
            r = requests.post(
                f"{api_url}/query",
                json={
                    "question": question,
                    "backend": backend,
                    "k_final": k_final,
                    "mode": mode,
                    "rrf_k": int(rrf_k),
                    "use_reranker": bool(use_reranker),
                },
                timeout=300,
            )
            r.raise_for_status()
            body = r.json()
        except Exception as e:
            st.error(f"Query failed: {e}")
            st.stop()

    if body["refused"]:
        st.warning(body["text"])
    else:
        st.markdown("### Answer")
        st.write(body["text"])

    st.markdown("### Sources")
    for c in body["citations"]:
        left, right = st.columns([2, 1])
        with left:
            score = c.get("score")
            score_str = f" · score {score:.3f}" if score is not None else ""
            page_str = f" · p.{c['page']}" if c.get("page") is not None else ""
            st.markdown(
                f"**[{c['modality']}]** `{c['doc_id']}`{page_str}{score_str}"
            )
        with right:
            img_path = c.get("image_path")
            if c["modality"] == "figure" and img_path and Path(img_path).exists():
                st.image(img_path, width=280)
