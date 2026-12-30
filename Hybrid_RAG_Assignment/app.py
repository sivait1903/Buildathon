import truststore; truststore.inject_into_ssl()
from dotenv import load_dotenv; load_dotenv(override=True)

import os
import streamlit as st
from hybrid_rag import HybridRAG, generate
from scrape import scrape

MODEL = "gpt-4.1-mini"

st.set_page_config(page_title="TN Paddy Schemes Chatbot", page_icon="🌾", layout="wide")
st.title("🌾 TN Paddy Schemes: Hybrid RAG Chatbot")

if not os.path.exists("schemes.md"):
    with st.spinner("Scraping TNAU portal..."):
        scrape()


@st.cache_resource
def get_rag(rebuild=False):
    return HybridRAG("schemes.md", rebuild=rebuild)


rag = get_rag()

if "msgs" not in st.session_state:
    st.session_state.msgs = []


def show_details(d):
    """Render where the context came from: Chroma (vector) and Neo4j (graph)."""
    with st.expander("Retrieval details: where the context came from"):
        t1, t2, t3 = st.tabs(["Chroma (vector)", "Neo4j (graph)", "Final context sent to LLM"])
        with t1:
            if not d["use_vector"]:
                st.info("Vector retrieval was turned off for this question.")
            elif not d["vector"]:
                st.warning("No passages found in Chroma.")
            for c, score in d["vector"]:
                st.markdown(
                    f"**Source:** Chroma collection `schemes` | chunk id `{c.get('id')}` | "
                    f"similarity `{score:.3f}`  \n"
                    f"**Scheme:** {c['scheme']}  \n**Category:** {c['section']}"
                )
                st.caption(c["text"][:600])
                st.divider()
        with t2:
            if not d["use_kg"]:
                st.info("Knowledge Graph enrichment was turned off for this question.")
            else:
                st.markdown("**Source:** Neo4j Aura (nodes: Scheme, Subsidy, Eligibility, Officer, Category)")
                st.write("Matched schemes:", d["schemes"] or "none")
                if d["facts"]:
                    st.dataframe(
                        [{"Scheme": a, "Relationship": b, "Target": c} for a, b, c in d["facts"]],
                        use_container_width=True,
                    )
                else:
                    st.warning("No graph facts found.")
        with t3:
            st.code(d["context"] or "(empty)", language="markdown")


with st.sidebar:
    st.header("Retrieval controls")
    use_vector = st.toggle("Vector retrieval (Chroma)", True)
    use_kg = st.toggle("Knowledge Graph enrichment (Neo4j)", True)
    show_src = st.toggle("Show retrieved sources", True)
    k = st.slider("Top-k passages", 1, 8, 4)
    st.caption(f"LLM: {MODEL}")

    st.divider()
    if st.button("🗑️ Clear chat history", use_container_width=True):
        st.session_state.msgs = []
        st.rerun()
    if st.button("🔄 Re-scrape and rebuild indexes", use_container_width=True):
        with st.spinner("Rebuilding..."):
            scrape()
            st.cache_resource.clear()
            get_rag(rebuild=True)
        st.session_state.msgs = []
        st.rerun()

    st.divider()
    n, e = rag.kg.stats()
    st.caption(f"{rag.vs.count()} vectors (Chroma) | {n} KG nodes | {e} edges (Neo4j)")
    st.markdown("**Try:** *Subsidy for storage bin?* · *Who do I contact for the Seed Village Scheme?* · "
                "*Pumpset subsidy for SC/ST farmers?*")

for m in st.session_state.msgs:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("details") and m.get("show_src"):
            show_details(m["details"])

if q := st.chat_input("Ask about paddy schemes in Tamil Nadu..."):
    st.session_state.msgs.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)

    with st.chat_message("assistant"):
        details = None
        if not (use_vector or use_kg):
            ans = "Enable at least one retrieval method in the sidebar."
            st.markdown(ans)
        else:
            with st.spinner("Retrieving and generating..."):
                r = rag.retrieve(q, use_vector, use_kg, k)
                ctx = rag.build_context(r)
                ans = generate(q, ctx, MODEL) if ctx else "No relevant information found."
            st.markdown(ans)
            details = {**r, "context": ctx, "use_vector": use_vector, "use_kg": use_kg}
            if show_src:
                show_details(details)

    st.session_state.msgs.append(
        {"role": "assistant", "content": ans, "details": details, "show_src": show_src})