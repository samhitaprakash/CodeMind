import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'backend'))

import streamlit as st
import git

st.set_page_config(
    page_title="CodeMind",
    page_icon="🧠",
    layout="wide"
)

# Import once, cache the imports
from retrieval import retrieve, load_resources, reload_resources
from agent import ask
from ingestion import ingest

# Load resources once at startup (happens in background)
@st.cache_resource
def initialize_models():
    load_resources()

# Call it but don't wait for it - loads in background
if 'models_loading' not in st.session_state:
    st.session_state.models_loading = True
    initialize_models()

st.title("🧠 CodeMind")
st.caption("Chat with any GitHub repository")

# sidebar
with st.sidebar:
    st.header("📁 Repository")
    github_url = st.text_input(
        "GitHub URL",
        placeholder="https://github.com/username/repo"
    )
    
    if st.button("Index Repository", type="primary"):
        if not github_url:
            st.error("Please enter a GitHub URL")
        elif not github_url.startswith("https://github.com/"):
            st.error("Invalid URL. Please enter a valid GitHub repository link like https://github.com/username/repo")
        elif len(github_url.strip("/").split("/")) < 5:
            st.error("Invalid URL. Make sure your link includes both username and repo name.")
        else:
            with st.spinner("Cloning and indexing repository..."):
                try:
                    ingest(github_url)
                    reload_resources()
                    st.session_state.repo_indexed = True
                    st.session_state.repo_url = github_url
                    st.session_state.chat_history = []
                    st.success("Repository indexed successfully!")
                except git.exc.GitCommandError:
                    st.error("Repository not found. Please check the URL and make sure the repo is public.")
                except Exception as e:
                    st.error(f"Something went wrong: {str(e)}")

    if "repo_url" in st.session_state:
        st.divider()
        st.caption(f"indexed: {st.session_state.repo_url}")

    st.divider()
    if st.button("Clear Chat"):
        st.session_state.chat_history = []
        st.rerun()

# initialize chat history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "repo_indexed" not in st.session_state:
    st.session_state.repo_indexed = False

# main chat area
if not st.session_state.repo_indexed:
    st.info("👈 Enter a GitHub URL in the sidebar and click Index Repository to get started")
    st.subheader("What you can ask:")
    st.markdown("""
    - Where is authentication handled?
    - How does price calculation work?
    - What does the order route do?
    - Where is MongoDB connected?
    - Explain the file structure
    - What APIs does this app expose?
    """)
else:
    # display chat history
    for human, ai, sources in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(human)
        with st.chat_message("assistant"):
            st.write(ai)
            with st.expander("📁 Sources"):
                for s in sources:
                    st.caption(f"- {s['file']} (lines {s['start_line']}-{s['end_line']})")

    # chat input
    query = st.chat_input("Ask anything about the codebase...")
    
    if query:
        with st.chat_message("user"):
            st.write(query)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                chunks = retrieve(query, top_k=5)
                answer = ask(query, [
                    (h, a) for h, a, _ in st.session_state.chat_history
                ])
            
            st.write(answer)
            
            with st.expander("📁 Sources"):
                seen = set()
                for r in chunks:
                    key = f"{r['file']} (lines {r['start_line']}-{r['end_line']})"
                    if key not in seen:
                        st.caption(f"- {key}")
                        seen.add(key)

        st.session_state.chat_history.append((query, answer, chunks))