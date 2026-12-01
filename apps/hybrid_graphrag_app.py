"""ADEGuard Hybrid GraphRAG Explorer (Streamlit).

Run from the repository root:
    streamlit run apps/hybrid_graphrag_app.py
"""

import graphviz
import pandas as pd
import streamlit as st

from adeguard.rag.hybrid_rag import HybridRAG

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="ADEGuard: Hybrid GraphRAG",
    page_icon="🧬",
    layout="wide"
)

# --- CSS FOR UI POLISH ---
st.markdown("""
<style>
    .stTextArea textarea {font-size: 16px !important;}
    div[data-testid="stMetricValue"] {font-size: 20px !important;}
    .report-card {background-color: #f0f2f6; padding: 15px; border-radius: 10px; margin-bottom: 10px; border-left: 5px solid #ff4b4b;}
</style>
""", unsafe_allow_html=True)

# --- HELPER: BUILD GRAPHVIZ DIAGRAM ---
def render_graphviz(graph_data):
    # Create a directed graph (Digraph)
    dot = graphviz.Digraph(comment='VAERS Network')
    dot.attr(rankdir='LR') # Left-to-Right layout
    dot.attr('node', shape='box', style='filled', fontname="Helvetica")
    
    # We use a set to keep track of added nodes to avoid duplicates
    added_nodes = set()

    for vid, data in graph_data.items():
        vid_str = str(vid)
        
        # 1. Report Node (Blue)
        if vid_str not in added_nodes:
            dot.node(vid_str, label=f"Report\n{vid_str}", fillcolor="#E6F3FF", color="#4F81BD")
            added_nodes.add(vid_str)
        
        # 2. Manufacturer Node (Green)
        manu = data.get('manufacturer', 'Unknown')
        if manu and manu != "Unknown":
            manu_str = str(manu)
            if manu_str not in added_nodes:
                dot.node(manu_str, label=manu_str, shape='ellipse', fillcolor="#E2F0D9", color="#9BBB59")
                added_nodes.add(manu_str)
            # Edge: Report -> Manufacturer
            dot.edge(vid_str, manu_str, label="received", color="#999999", fontsize="10")

        # 3. Symptom Nodes (Red)
        for sym in data.get('symptoms', []):
            sym_str = str(sym)
            if sym_str not in added_nodes:
                dot.node(sym_str, label=sym_str, shape='plaintext', fontcolor="#C0504D")
                added_nodes.add(sym_str)
            # Edge: Report -> Symptom
            dot.edge(vid_str, sym_str, color="#FFD9D9")

    return dot

# --- HEADER ---
col1, col2 = st.columns([1, 5])
with col1:
    st.image("https://img.icons8.com/color/96/network.png", width=80)
with col2:
    st.title("ADEGuard: Hybrid GraphRAG Explorer")
    st.markdown("Invoking **Vector Search (FAISS)** for text similarity + **Knowledge Graph (Neo4j)** for hidden connections.")

# --- LOAD SYSTEM ---
@st.cache_resource
def load_system():
    return HybridRAG()

try:
    rag = load_system()
except Exception as e:
    st.error(f"System failed to load. Check Neo4j connection. Error: {e}")
    st.stop()

# --- MAIN INTERFACE ---
query = st.text_area("Enter your clinical safety question:", height=100, 
                     value="What are the common symptoms reported for Pfizer vaccines?")

if st.button("🚀 Run Hybrid Analysis", type="primary"):
    if not query.strip():
        st.warning("Please enter a query.")
    else:
        with st.spinner("🔍 Scanning Vectors & Traversing Graph..."):
            result = rag.query(query)
            answer = result["answer"]
            docs = result["source_documents"]
            graph_data = result["graph_context"]

        # --- LAYOUT ---
        tab1, tab2, tab3 = st.tabs(["🤖 AI Analysis", "📄 Retrieved Reports", "🕸️ Network Visualization"])

        # TAB 1: The Answer
        with tab1:
            st.markdown(f"<div style='background-color: #e8f0fe; padding: 20px; border-radius: 10px; color: black;'>{answer}</div>", unsafe_allow_html=True)
            
            # Statistics
            all_symptoms = [s for d in graph_data.values() for s in d['symptoms']]
            all_manus = [d['manufacturer'] for d in graph_data.values()]
            
            if all_symptoms:
                from collections import Counter
                sym_counts = Counter(all_symptoms).most_common(5)
                m_col1, m_col2 = st.columns(2)
                with m_col1:
                    st.caption("Top Linked Symptoms")
                    st.write(pd.DataFrame(sym_counts, columns=["Symptom", "Count"]))
                with m_col2:
                    st.caption("Manufacturers Involved")
                    st.write(pd.DataFrame(Counter(all_manus).most_common(), columns=["Manufacturer", "Count"]))

        # TAB 2: The Text Evidence
        with tab2:
            for idx, row in docs.iterrows():
                vid = str(row['VAERS_ID'])
                g_info = graph_data.get(vid, {})
                with st.expander(f"Report {vid} (Relevance Score: {row['distance']:.4f})"):
                    st.markdown(f"**Clinical Note:** {row['doc_text']}")
                    st.markdown("---")
                    st.markdown(f"**🏥 Manufacturer (Graph):** {g_info.get('manufacturer', 'N/A')}")
                    st.markdown(f"**🤒 Symptoms (Graph):** {', '.join(g_info.get('symptoms', []))}")

        # TAB 3: The Graph Visualization (Native Graphviz)
        with tab3:
            st.markdown("### Interactive Relationship Map")
            st.info("Reports (Blue) → Manufacturers (Green) & Symptoms (Red Text)")
            
            if graph_data:
                # Render the Graphviz Chart
                dot = render_graphviz(graph_data)
                st.graphviz_chart(dot, use_container_width=True)
            else:
                st.warning("No graph connections found for these reports.")
