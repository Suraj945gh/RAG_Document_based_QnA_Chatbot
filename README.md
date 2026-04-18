# Document-based Chatbot using RAG 🤖

A robust, full-stack Retrieval-Augmented Generation (RAG) application that allows users to upload multiple documents (PDF/TXT) and ask questions. The chatbot strictly uses the provided context to answer questions, ensuring hallucination-free responses.

## 🚀 Features

- **Multi-Document Support:** Upload up to 10 PDF or TXT documents.
- **Deduplication:** Prevents uploading the exact same file twice.
- **Data Persistence:** FAISS vectors and document metadata are automatically saved to disk and survive server restarts.
- **Interactive Chat Interface:** ChatGPT-style conversational UI with persistent session history.
- **Local Embeddings:** Uses `fastembed` for blazing-fast, lightweight, local CPU vector embeddings.
- **Vector Storage:** Utilizes Facebook's `faiss-cpu` for efficient similarity search.
- **Serverless LLM Integration:** Powered by the HuggingFace Inference API (`meta-llama/Llama-3.1-8B-Instruct`).
- **Bonus:** Included `visualize.py` to generate interactive 3D PCA visualizations of your FAISS embeddings.

## 🛠️ Tech Stack

- **Backend:** FastAPI, Uvicorn, Python
- **Frontend:** Streamlit
- **Machine Learning & AI:** 
  - Embeddings: `fastembed` (BAAI/bge-small-en-v1.5)
  - Vector DB: `faiss-cpu`
  - LLM: `huggingface_hub` Inference API
- **Data Processing:** `PyPDF2`, `numpy`, `scikit-learn`, `plotly`

## ⚙️ Setup Instructions

### 1. Prerequisites
- Python 3.11+
- A free HuggingFace API Token.

**To get your FREE HuggingFace token:**
1. Go to huggingface.co → Sign up free
2. Top right → Settings → Access Tokens → New Token (read role is fine)
3. Go to [Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) → Click "Agree and access repository" (Required, or the API will reject you).

### 2. Installation
Clone the repository and install the dependencies:
```bash
pip install -r requirements.txt
```
*(Note: `fastembed` will download the BAAI/bge-small-en-v1.5 model (~130MB) on the first run)*

### 3. Environment Variables
Copy the `.env.example` file to `.env` and insert your HuggingFace API key:
```bash
HUGGINGFACEHUB_API_TOKEN="your_token_here"
```

## 🏃‍♂️ How to Run

You need to run the backend and the frontend simultaneously in two separate terminals.

**Terminal 1 (Backend):**
```bash
uvicorn backend.main:app --reload --port 8000
```

**Terminal 2 (Frontend):**
```bash
streamlit run frontend/app.py
```

## 📊 Visualizing Vectors (Bonus)
Once you have uploaded some documents and the backend has saved the FAISS indices, you can visualize the semantic groupings of your document chunks in 3D:
```bash
python visualize.py
```
This will generate and open `vectors_visualizer.html` in your browser.
