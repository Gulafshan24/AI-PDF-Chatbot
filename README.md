# 📄 AI PDF Chatbot

An AI-powered PDF chatbot built with Python that allows users to upload a PDF and ask questions about its content.

The application uses Retrieval-Augmented Generation (RAG) to find relevant information from the uploaded PDF and generate answers using a Groq-powered language model.

## 🚀 Features

- 📂 Upload PDF files
- 📖 Extract text from PDFs
- ✂️ Split PDF text into smaller chunks
- 🧠 Generate text embeddings using Hugging Face
- 🔎 Store and search document embeddings using FAISS
- 🤖 Generate answers using Groq LLM
- 💬 Ask questions directly about the uploaded PDF
- 🛡️ Prevents answers from being generated outside the uploaded document context

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Web application interface |
| PyPDF | PDF text extraction |
| LangChain | AI/RAG framework |
| Hugging Face | Text embeddings |
| FAISS | Vector database |
| Groq | Large Language Model |
| python-dotenv | Environment variable management |

## 🔄 How It Works

```text
Upload PDF
    ↓
Extract PDF Text
    ↓
Split Text into Chunks
    ↓
Generate Embeddings
    ↓
Store Embeddings in FAISS
    ↓
User Asks a Question
    ↓
Retrieve Relevant PDF Chunks
    ↓
Send Context to Groq LLM
    ↓
Generate Answer


## 👥 Contributors

- Gulafshan24 — Project development and integration
- AafiyaSamreenM — Project development, testing and documentation
