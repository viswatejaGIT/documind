# DocuMind - RAG Application

A professional Retrieval-Augmented Generation (RAG) application that allows users to upload PDF documents and chat with them using AI.

## Features

- 📄 PDF document upload and processing
- 🤖 AI-powered chat interface
- 🔍 Source document citations
- 💾 Conversation memory for follow-up questions
- ⚡ Fast local vector search with FAISS

## Tech Stack

- **Frontend:** Streamlit
- **Orchestrator:** LangChain
- **Vector Database:** FAISS (CPU-based)
- **Embeddings:** HuggingFace all-MiniLM-L6-v2
- **LLM:** OpenAI GPT-3.5-turbo
- **PDF Processing:** PyPDF

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the application:
```bash
streamlit run app.py
```

## Usage

1. Upload a PDF document using the sidebar
2. Click "Process Documents" to index the content
3. Start chatting with your document in the main interface
4. View source citations by expanding the "View Source Documents" section

## Configuration

The OpenAI API key is configured in `.streamlit/secrets.toml`.