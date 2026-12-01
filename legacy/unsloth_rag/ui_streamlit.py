"""LEGACY: Streamlit UI for the Unsloth prototype.

Run from this folder:  streamlit run ui_streamlit.py
"""

import streamlit as st
from rag_core import VaersRAG

@st.cache_resource
def load_rag():
    return VaersRAG()

st.set_page_config(page_title="VAERS ADE RAG (Unsloth)", layout="wide")
st.title("🧪 VAERS ADE RAG – Medical LLM (Unsloth)")

st.markdown(
    "Ask questions like: "
    "`What cardiac events are reported for Pfizer COVID vaccine in females age 30–50?`"
)

rag = load_rag()

query = st.text_input(
    "Your question about ADEs, drugs, or vaccines:",
    value="What neurological adverse events are reported for Moderna COVID vaccine in adults?"
)

col1, col2 = st.columns(2)
with col1:
    top_k = st.slider("Number of VAERS reports to retrieve", 5, 40, 10)
with col2:
    show_docs = st.checkbox("Show retrieved reports table", value=True)

if st.button("Run RAG analysis") and query.strip():
    with st.spinner("Thinking with Unsloth medical LLM..."):
        answer, docs = rag.answer(query, top_k=top_k)

    st.subheader("RAG Answer")
    st.write(answer)

    if show_docs:
        st.subheader("Retrieved VAERS reports")
        st.dataframe(
            docs[["VAERS_ID", "VAX_NAME", "VAX_TYPE", "AGE_YRS", "SEX"]]
        )
