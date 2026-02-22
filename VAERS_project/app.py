import streamlit as st
from rag_ollama import OllamaRAG

@st.cache_resource
def load_rag():
    return OllamaRAG(
        index_path="data/vaers_faiss.index",
        metadata_path="data/vaers_metadata.parquet",
        ollama_model="llama3.2:3b",
        top_k=5,
    )

def main():
    st.set_page_config(page_title="ADEGuard RAG – VAERS Explorer", layout="wide")
    st.title("ADEGuard: VAERS ADE RAG Explorer")

    st.write(
        "Ask questions about adverse events in your VAERS subset. "
        "Retrieval uses MiniLM + FAISS; generation runs locally via Ollama."
    )

    rag = load_rag()

    default_query = "Summarize myocarditis cases after COVID-19 mRNA vaccination."
    query = st.text_area("Enter your question:", value=default_query, height=100)

    if st.button("Run RAG", type="primary"):
        if not query.strip():
            st.warning("Please enter a question.")
            return

        with st.spinner("Retrieving reports and generating answer..."):
            answer, docs = rag.ask(query)

        st.subheader("RAG Answer")
        st.write(answer)

        st.subheader("Retrieved Reports")
        if docs:
            import pandas as pd
            df = pd.DataFrame(docs)
            display_cols = [
                c
                for c in [
                    "VAERS_ID",
                    "YEAR",
                    "VAX_NAME",
                    "VAX_TYPE",
                    "AGE_YRS",
                    "SEX",
                    "L_THREAT",
                    "DIED",
                    "SYMPTOM1",
                    "SYMPTOMS_STRUCT",
                    "SYMPTOM_TEXT",
                    "distance",
                ]
                if c in df.columns
            ]
            st.dataframe(df[display_cols], use_container_width=True)
        else:
            st.info("No reports retrieved.")

if __name__ == "__main__":
    main()
