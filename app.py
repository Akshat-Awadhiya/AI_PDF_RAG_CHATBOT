"""
AI PDF Chatbot - Document Assistant
Main Streamlit Application
"""
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import logging
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

import streamlit as st
import time
from pdf_processor import PDFProcessor
from vector_store import VectorStore
from rag_pipeline import RAGPipeline

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="AI PDF Chatbot",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    /* ---------- Global ---------- */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .main { background-color: #0f1117; }

    /* ---------- Sidebar ---------- */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1d2e 0%, #161829 100%);
        border-right: 1px solid #2d2f45;
    }

    /* ---------- Header ---------- */
    .app-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px 30px;
        border-radius: 16px;
        margin-bottom: 24px;
        display: flex;
        align-items: center;
        gap: 16px;
        box-shadow: 0 8px 32px rgba(102,126,234,0.3);
    }
    .app-header h1 { color: white; margin: 0; font-size: 1.8rem; font-weight: 700; }
    .app-header p  { color: rgba(255,255,255,0.85); margin: 4px 0 0; font-size: 0.95rem; }

    /* ---------- Status badges ---------- */
    .status-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-bottom: 12px;
    }
    .status-ready   { background: #1a3a2a; color: #4ade80; border: 1px solid #166534; }
    .status-pending { background: #3a2a0f; color: #fbbf24; border: 1px solid #92400e; }
    .status-error   { background: #3a0f0f; color: #f87171; border: 1px solid #991b1b; }

    /* ---------- Chat bubbles ---------- */
    .chat-container { display: flex; flex-direction: column; gap: 16px; }

    .user-bubble {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        padding: 14px 18px;
        border-radius: 18px 18px 4px 18px;
        max-width: 75%;
        align-self: flex-end;
        box-shadow: 0 4px 15px rgba(102,126,234,0.25);
        font-size: 0.95rem;
        line-height: 1.5;
        margin-left: auto;
    }

    .ai-bubble {
        background: #1e2035;
        border: 1px solid #2d2f45;
        color: #e2e8f0;
        padding: 14px 18px;
        border-radius: 18px 18px 18px 4px;
        max-width: 85%;
        align-self: flex-start;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
        font-size: 0.95rem;
        line-height: 1.6;
    }

    .bubble-label {
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 6px;
        opacity: 0.7;
    }

    /* ---------- Info cards ---------- */
    .info-card {
        background: #1e2035;
        border: 1px solid #2d2f45;
        border-radius: 12px;
        padding: 16px;
        margin: 10px 0;
    }
    .info-card h4 { color: #a78bfa; margin: 0 0 8px; font-size: 0.9rem; }
    .info-card p  { color: #94a3b8; margin: 0; font-size: 0.85rem; line-height: 1.5; }

    /* ---------- Feature buttons ---------- */
    .stButton > button {
        border-radius: 10px !important;
        font-weight: 600 !important;
        transition: all 0.2s ease !important;
    }
    .stButton > button:hover { transform: translateY(-1px); box-shadow: 0 4px 15px rgba(0,0,0,0.3) !important; }

    /* ---------- Divider ---------- */
    .custom-divider {
        border: none;
        border-top: 1px solid #2d2f45;
        margin: 20px 0;
    }

    /* ---------- File info ---------- */
    .file-info {
        background: #1a2535;
        border: 1px solid #1e40af;
        border-radius: 10px;
        padding: 12px 16px;
        margin: 10px 0;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .file-info span { color: #93c5fd; font-size: 0.88rem; font-weight: 500; }

    /* ---------- Source chunks ---------- */
    .source-chunk {
        background: #161829;
        border-left: 3px solid #667eea;
        padding: 10px 14px;
        margin: 6px 0;
        border-radius: 0 8px 8px 0;
        font-size: 0.82rem;
        color: #94a3b8;
        line-height: 1.5;
    }

    /* ---------- Empty state ---------- */
    .empty-state {
        text-align: center;
        padding: 60px 20px;
        color: #4a5568;
    }
    .empty-state .icon { font-size: 4rem; margin-bottom: 16px; }
    .empty-state h3 { color: #718096; font-size: 1.2rem; margin-bottom: 8px; }
    .empty-state p  { font-size: 0.9rem; line-height: 1.6; }

    /* ---------- Sidebar labels ---------- */
    .sidebar-section-title {
        color: #a78bfa;
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        margin: 16px 0 8px;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# SESSION STATE INIT
# ─────────────────────────────────────────────
defaults = {
    "chat_history": [],
    "vector_store": None,
    "rag_pipeline": None,
    "pdf_processed": False,
    "pdf_name": None,
    "pdf_chunks": 0,
    "api_key_set": False,
    "show_sources": False,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📄 AI PDF Chatbot")
    st.markdown("*Your intelligent document assistant*")
    st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)

    # ── API Key ──────────────────────────────
    st.markdown('<p class="sidebar-section-title">🔑 GROQ API Key</p>', unsafe_allow_html=True)
    api_key_input = st.text_input(
        "Enter your GROQ API Key",
        type="password",
        placeholder="sk-...",
        help="Get your key at https://platform.groq.com/api-keys",
        label_visibility="collapsed",
    )

    if api_key_input:
        os.environ["GROQ_API_KEY"] = api_key_input
        st.session_state.api_key_set = True
        st.markdown('<span class="status-badge status-ready">✓ API Key Set</span>', unsafe_allow_html=True)
    else:
        env_key = os.environ.get("GROQ_API_KEY", "")
        if env_key:
            st.session_state.api_key_set = True
            st.markdown('<span class="status-badge status-ready">✓ API Key from ENV</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="status-badge status-pending">⚠ API Key Required</span>', unsafe_allow_html=True)

    st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)

    # ── File Upload ──────────────────────────
    st.markdown('<p class="sidebar-section-title">📁 Upload Document</p>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Drop your PDF here",
        type=["pdf"],
        help="Upload a PDF document to start chatting",
        label_visibility="collapsed",
    )

    if uploaded_file:
        st.markdown(f"""
        <div class="file-info">
            <span>📎 {uploaded_file.name}</span>
        </div>
        """, unsafe_allow_html=True)
        st.caption(f"Size: {uploaded_file.size / 1024:.1f} KB")

        col1, col2 = st.columns([3, 1])
        with col1:
            process_btn = st.button("⚡ Process Document", use_container_width=True, type="primary")
        with col2:
            if st.session_state.pdf_processed:
                st.markdown("✅")

        if process_btn:
            if not st.session_state.api_key_set:
                st.error("Please enter your GROQ API key first.")
            else:
                with st.spinner("Processing document..."):
                    try:
                        # Step 1 – Extract text
                        progress = st.progress(0, text="Extracting text from PDF...")
                        processor = PDFProcessor()
                        pdf_bytes = uploaded_file.read()
                        chunks = processor.process_pdf(pdf_bytes)
                        progress.progress(35, text=f"Extracted {len(chunks)} text chunks...")

                        # Step 2 – Embeddings + FAISS
                        progress.progress(55, text="Generating embeddings...")
                        vs = VectorStore()
                        vs.create_vector_store(chunks)
                        progress.progress(80, text="Building vector index...")

                        # Step 3 – RAG pipeline
                        rag = RAGPipeline(vs.get_retriever())
                        progress.progress(100, text="Ready!")
                        time.sleep(0.4)

                        # Save to session
                        st.session_state.vector_store   = vs
                        st.session_state.rag_pipeline   = rag
                        st.session_state.pdf_processed  = True
                        st.session_state.pdf_name       = uploaded_file.name
                        st.session_state.pdf_chunks     = len(chunks)
                        st.session_state.chat_history   = []
                        progress.empty()
                        st.success("✅ Document processed successfully!")

                    except Exception as e:
                        st.error(f"Error processing PDF: {str(e)}")

    st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)

    # ── Document Info ────────────────────────
    if st.session_state.pdf_processed:
        st.markdown('<p class="sidebar-section-title">📊 Document Info</p>', unsafe_allow_html=True)
        st.markdown(f"""
        <div class="info-card">
            <h4>📄 {st.session_state.pdf_name}</h4>
            <p>
                🧩 Chunks indexed: <strong>{st.session_state.pdf_chunks}</strong><br>
                💬 Messages: <strong>{len(st.session_state.chat_history)}</strong><br>
                🗃 Vector DB: <strong>FAISS</strong><br>
                🤖 Model: <strong>Llama-3.1-8B (Groq)</strong>
            </p>
        </div>
        """, unsafe_allow_html=True)

    # ── Settings ─────────────────────────────
    st.markdown('<p class="sidebar-section-title">⚙️ Settings</p>', unsafe_allow_html=True)
    st.session_state.show_sources = st.toggle("Show source chunks", value=False)

    if st.session_state.pdf_processed:
        if st.button("🗑 Clear Chat History", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()
        if st.button("🔄 Reset & Upload New PDF", use_container_width=True):
            for k, v in defaults.items():
                st.session_state[k] = v
            st.rerun()

    st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)
    st.caption("Built with LangChain · FAISS · Groq · Streamlit")


# ─────────────────────────────────────────────
# MAIN PANEL – HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div class="app-header">
    <div style="font-size:2.5rem">📄</div>
    <div>
        <h1>AI PDF Chatbot</h1>
        <p>Upload a PDF and ask anything about its content — powered by RAG</p>
    </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# MAIN PANEL – FEATURE BUTTONS
# ─────────────────────────────────────────────
if st.session_state.pdf_processed:
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        summary_btn = st.button("📝 Summarize Document", use_container_width=True)
    with col2:
        keypoints_btn = st.button("🎯 Extract Key Points", use_container_width=True)
    with col3:
        topics_btn = st.button("🏷 List Main Topics", use_container_width=True)
    with col4:
        clear_btn = st.button("🗑 Clear Chat", use_container_width=True)

    # Handle feature buttons
    if summary_btn:
        with st.spinner("Generating summary..."):
            try:
                result = st.session_state.rag_pipeline.get_summary()
                st.session_state.chat_history.append({
                    "role": "user", "content": "📝 Generate a comprehensive summary of this document."
                })
                st.session_state.chat_history.append({
                    "role": "assistant", "content": result["answer"],
                    "sources": result.get("sources", [])
                })
            except Exception as e:
                st.error(f"Error: {e}")
        st.rerun()

    if keypoints_btn:
        with st.spinner("Extracting key points..."):
            try:
                result = st.session_state.rag_pipeline.get_key_points()
                st.session_state.chat_history.append({
                    "role": "user", "content": "🎯 Extract the key points from this document."
                })
                st.session_state.chat_history.append({
                    "role": "assistant", "content": result["answer"],
                    "sources": result.get("sources", [])
                })
            except Exception as e:
                st.error(f"Error: {e}")
        st.rerun()

    if topics_btn:
        with st.spinner("Listing topics..."):
            try:
                result = st.session_state.rag_pipeline.get_topics()
                st.session_state.chat_history.append({
                    "role": "user", "content": "🏷 What are the main topics discussed in this document?"
                })
                st.session_state.chat_history.append({
                    "role": "assistant", "content": result["answer"],
                    "sources": result.get("sources", [])
                })
            except Exception as e:
                st.error(f"Error: {e}")
        st.rerun()

    if clear_btn:
        st.session_state.chat_history = []
        st.rerun()

    st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)

# ─────────────────────────────────────────────
# MAIN PANEL – CHAT HISTORY
# ─────────────────────────────────────────────
chat_area = st.container()

with chat_area:
    if not st.session_state.pdf_processed:
        st.markdown("""
        <div class="empty-state">
            <div class="icon">📂</div>
            <h3>No document loaded yet</h3>
            <p>Upload a PDF using the sidebar on the left,<br>
            then click <strong>Process Document</strong> to get started.<br><br>
            Once processed, you can ask any question about its content!</p>
        </div>
        """, unsafe_allow_html=True)

    elif not st.session_state.chat_history:
        st.markdown("""
        <div class="empty-state">
            <div class="icon">💬</div>
            <h3>Document ready — start chatting!</h3>
            <p>Your document has been processed and indexed.<br>
            Ask any question below, or use the quick-action buttons above.</p>
        </div>
        """, unsafe_allow_html=True)

    else:
        st.markdown('<div class="chat-container">', unsafe_allow_html=True)
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                st.markdown(f"""
                <div>
                    <div class="bubble-label" style="text-align:right; color:#a78bfa;">You</div>
                    <div class="user-bubble">{msg["content"]}</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div>
                    <div class="bubble-label" style="color:#60a5fa;">🤖 AI Assistant</div>
                    <div class="ai-bubble">{msg["content"]}</div>
                </div>
                """, unsafe_allow_html=True)

                # Optional source chunks
                if st.session_state.show_sources and msg.get("sources"):
                    with st.expander("📚 View source chunks", expanded=False):
                        for i, src in enumerate(msg["sources"], 1):
                            st.markdown(f'<div class="source-chunk"><strong>Chunk {i}:</strong> {src[:400]}{"..." if len(src)>400 else ""}</div>', unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────
# MAIN PANEL – CHAT INPUT
# ─────────────────────────────────────────────
st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)

if st.session_state.pdf_processed:
    with st.container():
        col_input, col_send = st.columns([5, 1])
        with col_input:
            user_question = st.text_input(
                "Ask a question",
                placeholder="e.g. What is the main conclusion of this paper?",
                label_visibility="collapsed",
                key="user_input",
            )
        with col_send:
            send_btn = st.button("Send ➤", type="primary", use_container_width=True)

    if send_btn and user_question.strip():
        with st.spinner("Thinking..."):
            try:
                result = st.session_state.rag_pipeline.query(user_question)
                st.session_state.chat_history.append({"role": "user", "content": user_question})
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result.get("sources", []),
                })
            except Exception as e:
                st.session_state.chat_history.append({"role": "user", "content": user_question})
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": f"⚠️ Error generating response: {str(e)}",
                    "sources": [],
                })
        st.rerun()

    # Suggested questions
    if not st.session_state.chat_history:
        st.markdown("**💡 Try asking:**")
        suggestions = [
            "What is this document about?",
            "Summarize the main findings",
            "What are the key conclusions?",
            "Who are the authors or stakeholders mentioned?",
        ]
        cols = st.columns(len(suggestions))
        for col, suggestion in zip(cols, suggestions):
            with col:
                if st.button(suggestion, use_container_width=True):
                    with st.spinner("Thinking..."):
                        try:
                            result = st.session_state.rag_pipeline.query(suggestion)
                            st.session_state.chat_history.append({"role": "user", "content": suggestion})
                            st.session_state.chat_history.append({
                                "role": "assistant",
                                "content": result["answer"],
                                "sources": result.get("sources", []),
                            })
                        except Exception as e:
                            st.error(f"Error: {e}")
                    st.rerun()
else:
    st.info("👈 Upload and process a PDF from the sidebar to start chatting.")
