# DevDocs AI — Programming Documentation Assistant

A Streamlit RAG application that lets users create an account, upload programming documentation, and ask questions using semantic retrieval and the Groq API.

## Features

- Account registration and login with PBKDF2-HMAC-SHA256 password hashing.
- Upload PDF, DOCX, TXT, Markdown, and common source-code files.
- Text extraction, chunking, embeddings, and semantic similarity retrieval.
- Groq-powered answers grounded in retrieved document passages.
- Source filename references.
- Colourful responsive Streamlit interface.
- General programming Q&A when no documents are available.

## Project structure

```text
programming_documentation_assistant/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
└── .streamlit/
    └── config.toml
```

## Run locally

1. Install Python 3.10 or newer.
2. Download or clone this repository.
3. Open a terminal in the project folder.
4. Create and activate a virtual environment (recommended).
5. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

6. Create `.streamlit/secrets.toml` and add:

   ```toml
   GROQ_API_KEY = "paste_your_groq_api_key_here"
   ```

   Alternatively, set the `GROQ_API_KEY` environment variable.

7. Start the application:

   ```bash
   streamlit run app.py
   ```

The embedding model downloads the first time the document library is opened. This can take a few minutes and requires internet access.

## Get a Groq API key

Create or sign in to your Groq account and generate an API key from the Groq Console. Keep the key private. Never commit `secrets.toml` or paste the key into `app.py`.

## Upload to GitHub

1. Create a new GitHub repository.
2. Upload `app.py`, `requirements.txt`, `README.md`, `.gitignore`, and the `.streamlit` folder.
3. Do **not** upload `.streamlit/secrets.toml`, `users.db`, passwords, or API keys.

## Deploy on Streamlit Community Cloud

1. Sign in to Streamlit Community Cloud.
2. Choose **Create app** and select your GitHub repository.
3. Set the main file path to `app.py`.
4. Open the app's **Settings → Secrets** section.
5. Add:

   ```toml
   GROQ_API_KEY = "paste_your_groq_api_key_here"
   ```

6. Save and deploy.

## Important deployment and security notes

- This is a student-project prototype, not a production identity system.
- The SQLite user database is stored in the app filesystem. Streamlit Community Cloud local filesystem changes are not guaranteed to persist across rebuilds/restarts, and a single SQLite file is not suitable for multi-instance production use. For reliable accounts, replace SQLite with Supabase Auth or another managed identity provider and database.
- Uploaded document chunks and embeddings are kept in Streamlit session memory. They are not durable storage and may be cleared when a session resets.
- Do not upload confidential, personal, or sensitive documents.
- The app sends the question and retrieved text passages to Groq for response generation. Do not submit material you are not permitted to share with that service.
- AI output may be wrong. Verify code, dependencies, security advice, and technical decisions.
- Scanned/image-only PDFs require OCR; this version extracts selectable PDF text only.
- For a public production app, add rate limiting, file-size limits, malware scanning, per-user persistent storage, account recovery, and stronger authentication controls.

## Troubleshooting

**Missing Groq API key:** Add `GROQ_API_KEY` in `.streamlit/secrets.toml` locally or Streamlit Cloud Secrets.

**Embedding model download error:** Check internet access and available memory. The first model load downloads model files.

**PDF returns no text:** It may be scanned. OCR is not included in this prototype.

**Deployment memory issue:** Sentence Transformers and PyTorch are sizeable dependencies. Use a deployment environment with sufficient memory, or replace local embeddings with a hosted embedding service.
