# 📄 AI PDF Chatbot — Document Assistant

> A full-stack Generative AI web application that lets users upload any PDF and have a natural-language conversation with it, powered by **Retrieval-Augmented Generation (RAG)**.

---

## 🧠 Project Overview

| Field          | Detail                          |
|----------------|---------------------------------|
| **Domain**     | Generative AI / NLP             |
| **Tech Stack** | Python · Streamlit · LangChain · FAISS · OpenAI |
| **Level**      | B.Tech Final Year Project       |
| **Core AI Concept** | Retrieval-Augmented Generation (RAG) |

---

## 🏗 Architecture

```
PDF File
   │
   ▼
┌──────────────────┐
│  pdf_processor   │  ← PyPDF text extraction + RecursiveCharacterTextSplitter
└────────┬─────────┘
         │  text chunks
         ▼
┌──────────────────┐
│  vector_store    │  ← OpenAI embeddings (text-embedding-ada-002) + FAISS index
└────────┬─────────┘
         │  FAISS retriever
         ▼
┌──────────────────┐
│  rag_pipeline    │  ← RetrievalQA chain → GPT-3.5-turbo → Answer
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│     app.py       │  ← Streamlit UI (sidebar + chat interface)
└──────────────────┘
```

---

## 📁 Project Structure

```
pdf_chatbot/
│
├── app.py              ← Streamlit frontend (UI + session state)
├── pdf_processor.py    ← PDF text extraction & chunking
├── vector_store.py     ← FAISS vector DB + OpenAI embeddings
├── rag_pipeline.py     ← LangChain RetrievalQA chains
├── requirements.txt    ← Python dependencies
├── .env.example        ← Template for environment variables
└── README.md           ← This file
```

---

## ⚙️ Installation & Setup

### Prerequisites
- Python 3.9 or higher
- An OpenAI API key ([get one here](https://platform.openai.com/api-keys))

---

### Step 1 — Clone / Download the Project

```bash
# If using Git:
git clone https://github.com/your-username/pdf-chatbot.git
cd pdf-chatbot

# Or just navigate to the folder:
cd pdf_chatbot
```

---

### Step 2 — Create a Virtual Environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

---

### Step 3 — Install Dependencies

```bash
pip install -r requirements.txt
```

---

### Step 4 — Add Your OpenAI API Key

**Option A — Environment variable (recommended)**

```bash
# macOS / Linux
export OPENAI_API_KEY="sk-your-actual-key-here"

# Windows (Command Prompt)
set OPENAI_API_KEY=sk-your-actual-key-here

# Windows (PowerShell)
$env:OPENAI_API_KEY="sk-your-actual-key-here"
```

**Option B — .env file**

```bash
cp .env.example .env
# Open .env in any text editor and replace the placeholder with your real key
```

**Option C — In-app input (easiest for demo)**

Simply paste your API key in the sidebar text box when the app is running. No setup needed!

---

### Step 5 — Run the App

```bash
streamlit run app.py
```

The app will open automatically at **http://localhost:8501**

---

## 🚀 How to Use

1. **Enter your OpenAI API key** in the sidebar (or set it as an environment variable)
2. **Upload a PDF** using the file uploader in the sidebar
3. Click **⚡ Process Document** — this extracts text, generates embeddings, and builds the FAISS index
4. **Ask questions** in the chat input box at the bottom
5. Use the **quick-action buttons** (Summarize, Key Points, Topics) for instant insights
6. Toggle **Show source chunks** to see which parts of the PDF were used to generate each answer

---

## 🔑 Key Concepts Explained

### Retrieval-Augmented Generation (RAG)
RAG combines the power of information retrieval with large language model generation. Instead of relying on the model's training data, we:
1. Retrieve relevant passages from the document
2. Inject them into the prompt as context
3. Ask the LLM to answer using only that context

This makes answers **accurate, grounded, and document-specific**.

### Text Chunking
Large PDFs are split into overlapping chunks (default: 1000 chars, 200 overlap). Overlap ensures that sentences spanning chunk boundaries aren't lost.

### Vector Embeddings
Each chunk is converted into a high-dimensional numerical vector using OpenAI's `text-embedding-ada-002`. Semantically similar text produces similar vectors.

### FAISS Index
Facebook AI Similarity Search (FAISS) enables millisecond-speed nearest-neighbour search over thousands of embeddings, finding the most relevant chunks for each user query.

---

## 🛠 Configuration

| Parameter | Location | Default | Description |
|-----------|----------|---------|-------------|
| `chunk_size` | `pdf_processor.py` | 1000 | Characters per chunk |
| `chunk_overlap` | `pdf_processor.py` | 200 | Overlap between chunks |
| `top_k` | `vector_store.py` | 4 | Chunks retrieved per query |
| `model_name` | `rag_pipeline.py` | gpt-3.5-turbo | LLM for generation |
| `temperature` | `rag_pipeline.py` | 0.0 | Randomness (0=deterministic) |
| `embedding_model` | `vector_store.py` | text-embedding-ada-002 | Embedding model |

---

## 🐛 Troubleshooting

| Issue | Fix |
|-------|-----|
| `AuthenticationError` | Check your API key is correct and has credits |
| `No text extracted from PDF` | The PDF may be scanned/image-based — use an OCR tool first |
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` inside your virtual environment |
| App not opening | Make sure port 8501 is free; try `streamlit run app.py --server.port 8502` |
| Slow processing | Large PDFs take longer; try reducing `chunk_size` |

---

## 💡 Possible Enhancements

- [ ] Add OCR support for scanned PDFs (via `pytesseract`)
- [ ] Support multiple PDF uploads
- [ ] Swap OpenAI for a local Llama 3 model (via Ollama)
- [ ] Export chat history as PDF/Word
- [ ] Add user authentication
- [ ] Deploy to Streamlit Cloud or AWS

---

## 📚 References

- [LangChain Documentation](https://python.langchain.com/)
- [OpenAI API Reference](https://platform.openai.com/docs)
- [FAISS by Meta AI](https://github.com/facebookresearch/faiss)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [PyPDF Documentation](https://pypdf.readthedocs.io/)

---

## 📝 License

MIT License — free to use, modify, and distribute for academic and personal projects.

---

*Built as a B.Tech Final Year Generative AI Project*
