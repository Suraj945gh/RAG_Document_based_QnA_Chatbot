import os
import uuid
import io
import json
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
from dotenv import load_dotenv
from fastembed import TextEmbedding
import faiss
from PyPDF2 import PdfReader
from huggingface_hub import InferenceClient

# Load environment variables from .env file
load_dotenv()

# Initialize the HuggingFace InferenceClient once at startup using the token
hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
hf_client = InferenceClient(
    model="meta-llama/Llama-3.1-8B-Instruct",
    token=hf_token
)

# Initialize fastembed embedder once at startup (not inside each request)
# This runs fully locally, no API key needed
print("Initializing fastembed embedder...")
embedder = TextEmbedding("BAAI/bge-small-en-v1.5")
embedding_dimension = 384

# In-memory storage for documents
# key: document_id (uuid string) -> value: dictionary with doc data
documents_store = {}

# Setup Data Directories for Persistence
DATA_DIR = "data"
INDICES_DIR = os.path.join(DATA_DIR, "indices")
METADATA_FILE = os.path.join(DATA_DIR, "documents_metadata.json")

os.makedirs(INDICES_DIR, exist_ok=True)

# Load existing metadata and indices on startup
if os.path.exists(METADATA_FILE):
    try:
        with open(METADATA_FILE, "r") as f:
            metadata = json.load(f)
            for doc_id, doc_data in metadata.items():
                index_path = os.path.join(INDICES_DIR, f"{doc_id}.index")
                if os.path.exists(index_path):
                    faiss_index = faiss.read_index(index_path)
                    documents_store[doc_id] = {
                        "filename": doc_data["filename"],
                        "faiss_index": faiss_index,
                        "chunks": doc_data["chunks"],
                        "chunk_count": doc_data["chunk_count"]
                    }
        print(f"Loaded {len(documents_store)} documents from disk.")
    except Exception as e:
        print(f"Failed to load documents from disk: {e}")

def save_metadata():
    metadata_to_save = {}
    for doc_id, doc_data in documents_store.items():
        metadata_to_save[doc_id] = {
            "filename": doc_data["filename"],
            "chunks": doc_data["chunks"],
            "chunk_count": doc_data["chunk_count"]
        }
    with open(METADATA_FILE, "w") as f:
        json.dump(metadata_to_save, f)

# Initialize FastAPI app
app = FastAPI(title="Document-based Chatbot API")

# Add CORSMiddleware allowing all origins so Streamlit can talk to FastAPI
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic model to define the request body for /query endpoint
class QueryRequest(BaseModel):
    question: str
    document_id: str

# Chunking logic (written manually, no langchain)
def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

# Endpoint to upload, parse, chunk, embed, and store documents
@app.post("/upload-document")
async def upload_document(file: UploadFile = File(...)):
    # Validate file extension — only .pdf and .txt allowed, return HTTP 400 otherwise
    filename_lower = file.filename.lower()
    if not (filename_lower.endswith('.pdf') or filename_lower.endswith('.txt')):
        raise HTTPException(status_code=400, detail="Only .pdf and .txt files are allowed")
        
    # Read file bytes
    file_bytes = await file.read()
    text = ""
    
    # If PDF: extract all text using PyPDF2 PdfReader
    if filename_lower.endswith('.pdf'):
        try:
            reader = PdfReader(io.BytesIO(file_bytes))
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to read PDF: {str(e)}")
            
    # If TXT: decode bytes as utf-8
    elif filename_lower.endswith('.txt'):
        try:
            text = file_bytes.decode('utf-8')
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to read TXT: {str(e)}")
            
    if not text.strip():
        raise HTTPException(status_code=400, detail="Uploaded file is empty or text could not be extracted.")
        
    # Chunk the text using chunk_text()
    chunks = chunk_text(text)
    if not chunks:
        raise HTTPException(status_code=400, detail="Could not create chunks from text.")
        
    # Embed all chunks using fastembed TextEmbedding
    # fastembed returns numpy arrays — convert to list before storing
    embeddings_gen = embedder.embed(chunks)
    embeddings_list = list(embeddings_gen)
    
    # Convert the list of embeddings into a 2D numpy array for FAISS
    embeddings_np = np.array(embeddings_list).astype('float32')
    
    # Build a FAISS IndexFlatL2 index and add all embeddings
    faiss_index = faiss.IndexFlatL2(embedding_dimension)
    faiss_index.add(embeddings_np)
    
    # Store in documents_store with a new uuid4() as key
    doc_id = str(uuid.uuid4())
    documents_store[doc_id] = {
        "filename": file.filename,
        "faiss_index": faiss_index,
        "chunks": chunks,
        "chunk_count": len(chunks)
    }
    
    # Persist to disk
    faiss.write_index(faiss_index, os.path.join(INDICES_DIR, f"{doc_id}.index"))
    save_metadata()
    
    # Return JSON success message
    return {
        "document_id": doc_id,
        "filename": file.filename,
        "chunk_count": len(chunks),
        "message": "Uploaded successfully"
    }

# Endpoint to query a specific document using LLM
@app.post("/query")
async def query_document(request: QueryRequest):
    # Validate document_id exists in documents_store, return HTTP 404 if not
    if request.document_id not in documents_store:
        raise HTTPException(status_code=404, detail="Document not found")
        
    doc_data = documents_store[request.document_id]
    faiss_index = doc_data["faiss_index"]
    chunks = doc_data["chunks"]
    
    # Embed the question using the same fastembed embedder
    question_embedding_gen = embedder.embed([request.question])
    question_embedding_list = list(question_embedding_gen)
    question_embedding_np = np.array(question_embedding_list).astype('float32')
    
    # Search FAISS index for top 3 nearest chunks
    k = min(3, len(chunks)) # Handle cases where there are fewer than 3 chunks
    distances, indices = faiss_index.search(question_embedding_np, k)
    
    # Retrieve those 3 chunks by index from the stored chunks list
    retrieved_chunks = []
    for idx in indices[0]:
        if idx != -1 and idx < len(chunks):
            retrieved_chunks.append(chunks[idx])
            
    # Join them into a context string
    context = "\n\n".join(retrieved_chunks)
    
    # Build this exact prompt and send to HuggingFace Inference API
    prompt = f"""Answer ONLY from the context below. If the answer is not found
in the context, say exactly: 'I do not know based on the provided documents.'
Do not make up information. Do not use outside knowledge.
Context: {context}
Question: {request.question}
Answer:"""

    # Call HuggingFace Inference API (try primary model first, fallback if it fails)
    messages = [{"role": "user", "content": prompt}]
    try:
        response = hf_client.chat_completion(
            messages=messages,
            max_tokens=500,
            temperature=0.1
        )
        answer = response.choices[0].message.content.strip()
    except Exception as primary_e:
        print(f"Primary model failed: {primary_e}. Falling back to zephyr-7b-beta...")
        try:
            fallback_client = InferenceClient(
                model="HuggingFaceH4/zephyr-7b-beta",
                token=hf_token
            )
            response = fallback_client.chat_completion(
                messages=messages,
                max_tokens=500,
                temperature=0.1
            )
            answer = response.choices[0].message.content.strip()
        except Exception as fallback_e:
            raise HTTPException(status_code=500, detail=f"LLM request failed: {str(fallback_e)}")
            
    # Return JSON with the answer
    return {
        "answer": answer,
        "question": request.question,
        "document_id": request.document_id
    }

# Endpoint to get a list of all uploaded documents
@app.get("/documents")
async def get_documents():
    # Returns a list of dictionaries containing doc metadata
    docs_list = []
    for doc_id, doc_data in documents_store.items():
        docs_list.append({
            "document_id": doc_id,
            "filename": doc_data["filename"],
            "chunk_count": doc_data["chunk_count"]
        })
    return docs_list

# Endpoint to delete a specific document
@app.delete("/documents/{document_id}")
async def delete_document(document_id: str):
    # Removes entry from documents_store
    if document_id in documents_store:
        del documents_store[document_id]
        
        # Remove index file from disk
        index_path = os.path.join(INDICES_DIR, f"{document_id}.index")
        if os.path.exists(index_path):
            os.remove(index_path)
            
        # Save updated metadata
        save_metadata()
        
        return {"message": "Deleted successfully"}
    else:
        raise HTTPException(status_code=404, detail="Document not found")
