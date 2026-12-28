import os
import re
import sqlite3
import hashlib
import hmac
import secrets
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np
import streamlit as st
from groq import Groq
from pypdf import PdfReader
from docx import Document
from sentence_transformers import SentenceTransformer

APP_DIR = Path(__file__).parent
DB_PATH = APP_DIR / "users.db"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SUPPORTED_TYPES = ["pdf", "docx", "txt", "md", "py", "java", "cpp", "c", "js", "kt"]

st.set_page_config(
    page_title="DevDocs AI | Programming Documentation Assistant",
    page_icon="💻",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Styling ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: linear-gradient(135deg, #f6f8ff 0%, #f4f0ff 48%, #eefaff 100%); }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #101a3c 0%, #20265b 58%, #293b75 100%); }
[data-testid="stSidebar"] * { color: #f5f7ff !important; }
.hero {
  padding: 2.1rem 2rem; border-radius: 24px; color: white;
  background: linear-gradient(115deg, #182653 0%, #5146c8 55%, #11a6b5 100%);
  box-shadow: 0 14px 35px rgba(42,54,130,.18); margin-bottom: 1.2rem;
}
.hero h1 { font-family: 'Space Grotesk', sans-serif; font-size: clamp(2rem,4vw,3rem); margin: 0; color: white; }
.hero p { color: #e7edff; font-size: 1.05rem; margin: .55rem 0 0; }
.section-title { font-family:'Space Grotesk',sans-serif; color:#182653; font-size:1.35rem; font-weight:700; margin: .6rem 0; }
.feature-card {
  background: rgba(255,255,255,.92); border: 1px solid #e5e9fb;
  border-radius: 18px; padding: 1.15rem; min-height: 150px;
  box-shadow: 0 7px 22px rgba(40,55,120,.06);
}
.feature-card h3 { color:#202b58; margin:.2rem 0 .45rem; font-size:1.05rem; }
.feature-card p { color:#65708d; font-size:.92rem; margin:0; }
.small-muted { color:#64708b; font-size:.88rem; }
.stButton>button, .stDownloadButton>button {
  border:0; border-radius:11px; font-weight:700;
  background:linear-gradient(100deg,#5146c8,#168eaa); color:white;
}
.stButton>button:hover, .stDownloadButton>button:hover { color:white; border:0; filter:brightness(1.07); }
[data-testid="stMetric"] { background:white; border:1px solid #e7eafa; padding:14px; border-radius:15px; }
div[data-testid="stChatMessage"] { background:rgba(255,255,255,.82); border:1px solid #e7eafa; border-radius:14px; }
hr { border-color:#e3e8f7; }
</style>
""", unsafe_allow_html=True)

# ---------- Authentication ----------
def db_connection():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute("""CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        email TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL,
        salt TEXT NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )""")
    conn.commit()
    return conn

def hash_password(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 260_000).hex()

def create_user(username: str, email: str, password: str) -> Tuple[bool, str]:
    username, email = username.strip(), email.strip().lower()
    if not re.fullmatch(r"[A-Za-z0-9_.-]{3,24}", username):
        return False, "Username must be 3–24 characters and use letters, numbers, dot, dash, or underscore."
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        return False, "Please enter a valid email address."
    if len(password) < 8:
        return False, "Password must contain at least 8 characters."
    salt = secrets.token_hex(16)
    digest = hash_password(password, salt)
    try:
        with db_connection() as conn:
            conn.execute(
                "INSERT INTO users(username,email,password_hash,salt) VALUES(?,?,?,?)",
                (username, email, digest, salt),
            )
        return True, "Account created. You can now log in."
    except sqlite3.IntegrityError:
        return False, "That username or email is already registered."

def authenticate(login: str, password: str):
    with db_connection() as conn:
        row = conn.execute(
            "SELECT id, username, email, password_hash, salt FROM users WHERE lower(username)=lower(?) OR lower(email)=lower(?)",
            (login.strip(), login.strip()),
        ).fetchone()
    if not row:
        return None
    candidate = hash_password(password, row[4])
    if hmac.compare_digest(candidate, row[3]):
        return {"id": row[0], "username": row[1], "email": row[2]}
    return None

# ---------- Document processing / RAG ----------
@st.cache_resource(show_spinner="Loading the local embedding model (first run may take a minute)...")
def load_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL)

def extract_text(uploaded_file) -> str:
    name = uploaded_file.name.lower()
    if name.endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if name.endswith(".docx"):
        doc = Document(uploaded_file)
        return "\n".join(p.text for p in doc.paragraphs)
    raw = uploaded_file.getvalue()
    return raw.decode("utf-8", errors="ignore")

def split_into_chunks(text: str, chunk_size: int = 900, overlap: int = 150) -> List[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    chunks, start = [], 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + chunk_size // 2, end)
            if boundary > start:
                end = boundary
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks

def add_document(uploaded_file, model):
    text = extract_text(uploaded_file)
    chunks = split_into_chunks(text)
    if not chunks:
        return 0, "No readable text was found in this file."
    vectors = model.encode(chunks, normalize_embeddings=True, show_progress_bar=False)
    for chunk, vector in zip(chunks, vectors):
        st.session_state.doc_chunks.append({
            "text": chunk,
            "source": uploaded_file.name,
            "vector": np.asarray(vector, dtype=np.float32),
        })
    return len(chunks), None

def retrieve_context(question: str, model, top_k: int = 5):
    records = st.session_state.doc_chunks
    if not records:
        return []
    q_vector = model.encode([question], normalize_embeddings=True, show_progress_bar=False)[0]
    scored = [(float(np.dot(q_vector, item["vector"])), item) for item in records]
    scored.sort(key=lambda x: x[0], reverse=True)
    return [item for score, item in scored[:top_k] if score > 0.15]

def get_groq_client():
    api_key = st.secrets.get("GROQ_API_KEY", "") if hasattr(st, "secrets") else ""
    api_key = api_key or os.getenv("GROQ_API_KEY", "")
    if not api_key:
        return None
    return Groq(api_key=api_key)

def answer_question(question: str, client, model_name: str, model):
    context_items = retrieve_context(question, model)
    if context_items:
        context = "\n\n".join(
            f"[Source: {item['source']}]\n{item['text']}" for item in context_items
        )
        system_prompt = (
            "You are DevDocs AI, a precise programming documentation assistant. "
            "Prioritize the supplied retrieved context. Do not invent documentation details. "
            "If the context does not contain the answer, say so clearly, then optionally give "
            "general programming guidance labelled as general knowledge. Explain code safely "
            "and clearly. Cite source filenames in your answer."
        )
    else:
        context = "No documents have been uploaded or no relevant passages were retrieved."
        system_prompt = (
            "You are DevDocs AI, a helpful programming assistant. Answer accurately and clearly. "
            "If the user expects an answer from uploaded documentation but no relevant context "
            "was found, disclose that and distinguish general knowledge from document-grounded claims."
        )
    completion = client.chat.completions.create(
        model=model_name,
        temperature=0.2,
        max_tokens=1400,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Retrieved documentation:\n{context}\n\nQuestion: {question}"},
        ],
    )
    return completion.choices[0].message.content, context_items

# ---------- Session state ----------
defaults = {
    "user": None, "doc_chunks": [], "uploaded_names": [], "chat_history": [],
    "active_page": "Dashboard",
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# ---------- Login screen ----------
if st.session_state.user is None:
    st.markdown("""
    <div class="hero">
      <h1>💻 DevDocs AI</h1>
      <p>Your intelligent programming documentation companion — powered by RAG and Groq.</p>
    </div>
    """, unsafe_allow_html=True)
    left, right = st.columns([1.05, 1])
    with left:
        st.image(
            "https://images.unsplash.com/photo-1516321318423-f06f85e504b3?auto=format&fit=crop&w=1100&q=85",
            use_container_width=True,
        )
        st.markdown("### Learn from your own documentation")
        st.write("Upload technical documents, retrieve relevant passages, and ask questions in natural language.")
    with right:
        st.markdown("### Welcome")
        login_tab, signup_tab = st.tabs(["Login", "Create account"])
        with login_tab:
            with st.form("login_form"):
                login_name = st.text_input("Username or email")
                login_password = st.text_input("Password", type="password")
                submitted = st.form_submit_button("Login", use_container_width=True)
            if submitted:
                user = authenticate(login_name, login_password)
                if user:
                    st.session_state.user = user
                    st.session_state.doc_chunks = []
                    st.session_state.uploaded_names = []
                    st.session_state.chat_history = []
                    st.rerun()
                else:
                    st.error("Incorrect username/email or password.")
        with signup_tab:
            with st.form("signup_form"):
                new_username = st.text_input("Choose a username")
                new_email = st.text_input("Email address")
                new_password = st.text_input("Create password", type="password")
                confirm_password = st.text_input("Confirm password", type="password")
                create_submitted = st.form_submit_button("Create account", use_container_width=True)
            if create_submitted:
                if new_password != confirm_password:
                    st.error("Passwords do not match.")
                else:
                    ok, message = create_user(new_username, new_email, new_password)
                    (st.success if ok else st.error)(message)
    st.caption("Demo note: SQLite authentication is suitable for a student prototype. For production use, move accounts to a managed database such as Supabase and configure persistent storage.")
    st.stop()

# ---------- Main application ----------
with st.sidebar:
    st.markdown("# 💻 DevDocs AI")
    st.caption("PROGRAMMING KNOWLEDGE HUB")
    st.markdown("---")
    st.markdown(f"Signed in as **{st.session_state.user['username']}**")
    page = st.radio("Navigation", ["Dashboard", "Documentation Library", "Ask DevDocs", "About"], label_visibility="collapsed")
    st.markdown("---")
    if st.button("Log out", use_container_width=True):
        st.session_state.user = None
        st.session_state.doc_chunks = []
        st.session_state.uploaded_names = []
        st.session_state.chat_history = []
        st.rerun()
    st.markdown("<div style='font-size:.78rem;color:#dce4ff'>Built with Python • Streamlit • Groq • RAG</div>", unsafe_allow_html=True)

if page == "Dashboard":
    st.markdown("""
    <div class="hero">
      <h1>Build knowledge. Understand code.</h1>
      <p>Ask smarter questions using your programming documents and an AI assistant grounded in retrieved sources.</p>
    </div>
    """, unsafe_allow_html=True)
    m1, m2, m3 = st.columns(3)
    m1.metric("Documents added", len(st.session_state.uploaded_names))
    m2.metric("Text chunks indexed", len(st.session_state.doc_chunks))
    m3.metric("AI engine", "Groq API")
    st.markdown('<div class="section-title">Explore your developer workspace</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    cards = [
        ("📚", "Document library", "Upload PDFs, Word files, source code, and text documentation."),
        ("🔎", "Semantic search", "Find relevant passages by meaning instead of exact keywords."),
        ("🤖", "AI explanations", "Ask questions and receive clear answers with source filenames."),
    ]
    for col, (emoji, title, desc) in zip([c1,c2,c3], cards):
        with col:
            st.markdown(f'<div class="feature-card"><div style="font-size:2rem">{emoji}</div><h3>{title}</h3><p>{desc}</p></div>', unsafe_allow_html=True)
    st.markdown("### Supported programming topics")
    langs = st.columns(6)
    for col, (icon, name) in zip(langs, [("🐍","Python"),("☕","Java"),("⚙️","C/C++"),("🌐","JavaScript"),("📱","Kotlin"),("🧩","Other")]):
        with col:
            st.markdown(f'<div class="feature-card" style="text-align:center;min-height:95px"><div style="font-size:1.5rem">{icon}</div><b>{name}</b></div>', unsafe_allow_html=True)
    st.info("Start by opening **Documentation Library** and uploading your programming documents.")

elif page == "Documentation Library":
    st.markdown('<div class="section-title">📚 Documentation Library</div>', unsafe_allow_html=True)
    st.write("Upload your programming documentation. Files are processed into searchable text chunks for RAG.")
    model = load_embedding_model()
    uploaded = st.file_uploader(
        "Choose documentation files",
        type=SUPPORTED_TYPES,
        accept_multiple_files=True,
        help="Supported: PDF, DOCX, TXT, MD, PY, JAVA, CPP, C, JS, KT",
    )
    if uploaded:
        for file in uploaded:
            if file.name not in st.session_state.uploaded_names:
                with st.spinner(f"Processing {file.name}..."):
                    try:
                        count, error = add_document(file, model)
                        if error:
                            st.warning(f"{file.name}: {error}")
                        else:
                            st.session_state.uploaded_names.append(file.name)
                            st.success(f"Indexed {file.name} — {count} chunks created.")
                    except Exception as exc:
                        st.error(f"Could not process {file.name}: {exc}")
    st.markdown("### Indexed files")
    if st.session_state.uploaded_names:
        for name in st.session_state.uploaded_names:
            st.markdown(f"📄 **{name}**")
        if st.button("Clear my current document index"):
            st.session_state.doc_chunks = []
            st.session_state.uploaded_names = []
            st.session_state.chat_history = []
            st.rerun()
    else:
        st.info("No documents uploaded in this session yet.")
    st.caption("For privacy, document text and embeddings are kept in the active Streamlit session memory and are cleared when you log out or the session resets.")

elif page == "Ask DevDocs":
    st.markdown('<div class="section-title">🤖 Ask DevDocs AI</div>', unsafe_allow_html=True)
    st.write("Ask about your uploaded documentation or request general programming explanations.")
    if not st.session_state.doc_chunks:
        st.warning("You have not indexed any documents yet. You can still ask general programming questions; upload documents for document-grounded answers.")
    client = get_groq_client()
    if client is None:
        st.error("Groq API key is missing. Add GROQ_API_KEY to Streamlit Secrets or your environment variables.")
        st.code('GROQ_API_KEY = "your_groq_api_key"', language="toml")
    model_name = st.selectbox("Groq model", ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"], index=0)
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    question = st.chat_input("Ask a programming question...")
    if question:
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        if client is None:
            st.error("Add your Groq API key before asking the AI to generate an answer.")
        else:
            with st.chat_message("assistant"):
                with st.spinner("Searching documentation and preparing your answer..."):
                    try:
                        embedding_model = load_embedding_model()
                        response, sources = answer_question(question, client, model_name, embedding_model)
                        st.markdown(response)
                        if sources:
                            unique_sources = list(dict.fromkeys(item["source"] for item in sources))
                            st.markdown("**Retrieved sources:** " + ", ".join(unique_sources))
                        st.session_state.chat_history.append({"role": "assistant", "content": response})
                    except Exception as exc:
                        st.error(f"An error occurred while generating the answer: {exc}")
    if st.session_state.chat_history and st.button("Clear chat history"):
        st.session_state.chat_history = []
        st.rerun()

else:
    st.markdown('<div class="section-title">About DevDocs AI</div>', unsafe_allow_html=True)
    st.image("https://images.unsplash.com/photo-1518770660439-4636190af475?auto=format&fit=crop&w=1400&q=85", use_container_width=True)
    st.markdown("""
    **DevDocs AI** is a Retrieval-Augmented Generation (RAG) application for learning and exploring programming documentation.

    **How it works**
    1. Upload technical documents.
    2. Text is extracted and split into smaller chunks.
    3. Sentence Transformers converts chunks into embeddings.
    4. Similarity search retrieves relevant passages for each question.
    5. Groq generates an answer using the retrieved context.

    **Important limitations**
    - Answers can still be incorrect; verify important code and technical decisions.
    - Scanned PDFs may need OCR before their text can be retrieved.
    - The current prototype keeps uploaded document indexes in session memory.
    - SQLite file storage on Streamlit Community Cloud is not guaranteed to persist across rebuilds or restarts. Use a managed database for production accounts.
    """)
    st.markdown("**Built using:** Python · Streamlit · Groq · Sentence Transformers · NumPy · SQLite")
