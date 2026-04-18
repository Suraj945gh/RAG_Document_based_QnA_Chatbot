import os
import json
import faiss
import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.decomposition import PCA

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

if os.path.exists(os.path.join(BASE_DIR, "backend", "data", "documents_metadata.json")):
    DATA_DIR = os.path.join(BASE_DIR, "backend", "data")
else:
    DATA_DIR = os.path.join(BASE_DIR, "data")

INDICES_DIR = os.path.join(DATA_DIR, "indices")
METADATA_FILE = os.path.join(DATA_DIR, "documents_metadata.json")

def main():
    if not os.path.exists(METADATA_FILE):
        print("No documents_metadata.json found. Please upload some documents in the Streamlit app first.")
        return

    with open(METADATA_FILE, "r") as f:
        metadata = json.load(f)

    if not metadata:
        print("No documents stored in metadata.")
        return

    all_embeddings = []
    all_chunks = []
    all_filenames = []

    print("Loading vectors from FAISS indices on disk...")
    for doc_id, doc_data in metadata.items():
        index_path = os.path.join(INDICES_DIR, f"{doc_id}.index")
        if not os.path.exists(index_path):
            continue

        # Load the FAISS index
        faiss_index = faiss.read_index(index_path)
        
        num_vectors = faiss_index.ntotal
        if num_vectors > 0:
            # For IndexFlatL2, we can easily reconstruct the original vectors
            vectors = np.zeros((num_vectors, faiss_index.d), dtype=np.float32)
            for i in range(num_vectors):
                vectors[i] = faiss_index.reconstruct(i)
            
            all_embeddings.append(vectors)
            all_chunks.extend(doc_data["chunks"])
            all_filenames.extend([doc_data["filename"]] * num_vectors)

    if not all_embeddings:
        print("No vectors found to visualize.")
        return

    # Combine all vectors into one large numpy array
    X = np.vstack(all_embeddings)
    
    print(f"Total chunks to visualize: {len(X)}")
    print(f"Original vector dimensions: {X.shape[1]}")
    
    # We need at least 3 vectors to do 3D PCA
    n_components = min(3, len(X))
    if n_components < 3:
        print(f"Warning: Only {len(X)} chunks available. Need at least 3 for a 3D plot. Generating a {n_components}D plot instead.")
    
    print(f"Running PCA to compress dimensions to {n_components}D...")
    pca = PCA(n_components=n_components)
    X_reduced = pca.fit_transform(X)

    # Truncate text for hover info so it fits nicely on screen
    hover_texts = [chunk[:150] + "..." if len(chunk) > 150 else chunk for chunk in all_chunks]

    # Create a DataFrame for Plotly
    df_data = {
        'Document': all_filenames,
        'Text_Snippet': hover_texts
    }
    for i in range(n_components):
        df_data[f'PCA{i+1}'] = X_reduced[:, i]
        
    df = pd.DataFrame(df_data)

    print("Generating interactive plot...")
    
    if n_components == 3:
        fig = px.scatter_3d(
            df, 
            x='PCA1', y='PCA2', z='PCA3',
            color='Document',
            hover_name='Document',
            hover_data={'Text_Snippet': True, 'PCA1': False, 'PCA2': False, 'PCA3': False},
            title="FAISS Document Embeddings Visualization (PCA 3D)"
        )
    elif n_components == 2:
        fig = px.scatter(
            df, 
            x='PCA1', y='PCA2',
            color='Document',
            hover_name='Document',
            hover_data={'Text_Snippet': True, 'PCA1': False, 'PCA2': False},
            title="FAISS Document Embeddings Visualization (PCA 2D)"
        )
    else:
        print("Not enough data to plot (need at least 2 chunks).")
        return

    # Tweak visual settings
    fig.update_traces(marker=dict(size=6, opacity=0.8, line=dict(width=1, color='DarkSlateGrey')))
    fig.update_layout(margin=dict(l=0, r=0, b=0, t=40))

    # Save to HTML and open automatically
    html_file = "vectors_visualizer.html"
    fig.write_html(html_file)
    print(f"\nVisualization saved to {html_file}")
    
    # Try to open automatically in default web browser
    try:
        import webbrowser
        webbrowser.open(f"file://{os.path.abspath(html_file)}")
        print("Opening in your browser...")
    except:
        pass

if __name__ == "__main__":
    main()
