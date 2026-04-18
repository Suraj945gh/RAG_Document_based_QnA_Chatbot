import streamlit as st
import requests

# Constants at the top
API_BASE = "http://localhost:8000"

# Set page config
st.set_page_config(page_title="Document Chatbot", page_icon="💬", layout="wide")

# Use st.session_state to persist chat history between rerenders
if "messages" not in st.session_state:
    st.session_state["messages"] = []

# Function to fetch documents from the backend
def fetch_documents():
    try:
        response = requests.get(f"{API_BASE}/documents")
        response.raise_for_status()
        return response.json()
    except Exception as e:
        st.error(f"Failed to fetch documents: {e}")
        return []

# Function to delete a document
def delete_document(doc_id):
    try:
        response = requests.delete(f"{API_BASE}/documents/{doc_id}")
        response.raise_for_status()
    except Exception as e:
        st.error(f"Failed to delete document: {e}")

# Left Sidebar setup
with st.sidebar:
    # New Chat Button
    if st.button("💬 New Chat", use_container_width=True):
        st.session_state["messages"] = []
        st.rerun()
        
    st.divider()

    # Fetch GET /documents early so we can check limits and duplicates
    documents = fetch_documents()
    existing_filenames = [doc["filename"] for doc in documents]

    st.header("📂 Upload Document")
    
    # st.file_uploader without type constraint for custom UI validation, allowing multiple files
    uploaded_files = st.file_uploader("Select files", accept_multiple_files=True)
    
    # "Upload Files" button triggers POST to /upload-document
    if st.button("Upload Files"):
        if uploaded_files:
            # Filter out duplicates
            new_files_to_upload = []
            for f in uploaded_files:
                if f.name in existing_filenames:
                    st.warning(f"File '{f.name}' is already in My Documents. Skipping duplicate.")
                else:
                    new_files_to_upload.append(f)
            
            # Check global limit of 10 documents
            if len(documents) + len(new_files_to_upload) > 10:
                st.error(f"You can only store up to 10 documents. You currently have {len(documents)} documents, and are trying to add {len(new_files_to_upload)} new ones.")
            else:
                # Upload the non-duplicate files
                for uploaded_file in new_files_to_upload:
                    # Custom validation for unsupported files
                    filename_lower = uploaded_file.name.lower()
                    if not (filename_lower.endswith('.pdf') or filename_lower.endswith('.txt')):
                        st.error(f"❌ '{uploaded_file.name}' is not supported. Only .pdf and .txt files are allowed.")
                        continue
                        
                    with st.spinner(f"Processing {uploaded_file.name}..."):
                        try:
                            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                            response = requests.post(f"{API_BASE}/upload-document", files=files)
                            response.raise_for_status()
                            data = response.json()
                            
                            # On success: green st.success() showing filename and chunk count
                            st.success(f"Uploaded {data['filename']} successfully! (Chunks: {data['chunk_count']})")
                        except Exception as e:
                            st.error(f"Upload failed for {uploaded_file.name}: {e}")
                
                # Fetch documents again to refresh the list instantly if any files were uploaded
                if new_files_to_upload:
                    documents = fetch_documents()
        else:
            st.warning("Please select files to upload.")
            
    st.divider()
    
    st.header("📋 My Documents")
    
    # For each doc show: filename + 🗑️ Delete button
    if documents:
        for doc in documents:
            col1, col2 = st.columns([4, 1])
            with col1:
                st.write(doc["filename"])
            with col2:
                # Delete button triggers DELETE /documents/{id} and refreshes list
                if st.button("🗑️", key=f"del_{doc['document_id']}"):
                    delete_document(doc["document_id"])
                    st.rerun()
    else:
        st.write("No documents uploaded yet.")

# Main Area setup
st.title("Intellify Chatbot")

# If no documents uploaded: show an info message
if not documents:
    st.info("Please upload a document from the sidebar first.")
else:
    # st.selectbox to pick which document to query
    doc_options = {doc["filename"]: doc["document_id"] for doc in documents}
    selected_filename = st.selectbox("Select a document to query:", options=list(doc_options.keys()))
    selected_doc_id = doc_options[selected_filename]

    st.divider()

    # Display chat history using st.chat_message
    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # st.chat_input at bottom: "Ask a question about your document..."
    if question := st.chat_input("Ask a question about your document..."):
        # Append question to session_state messages
        st.session_state["messages"].append({"role": "user", "content": question})
        
        # Display user question immediately
        with st.chat_message("user"):
            st.markdown(question)
            
        # Show thinking spinner and make request to backend
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                try:
                    # POST to /query with question and selected document_id
                    payload = {
                        "question": question,
                        "document_id": selected_doc_id
                    }
                    response = requests.post(f"{API_BASE}/query", json=payload)
                    response.raise_for_status()
                    
                    data = response.json()
                    answer = data.get("answer", "No answer could be generated.")
                    
                    # Display answer and append to session_state
                    st.markdown(answer)
                    st.session_state["messages"].append({"role": "assistant", "content": answer})
                    
                except Exception as e:
                    # Show st.error() on failure
                    error_msg = f"Failed to get answer: {e}"
                    st.error(error_msg)
                    st.session_state["messages"].append({"role": "assistant", "content": error_msg})
