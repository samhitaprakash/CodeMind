import os
import git
import shutil
import stat
from pathlib import Path
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle
from chunker import get_chunks_for_file

load_dotenv()

SUPPORTED_EXTENSIONS = ['.py', '.js', '.ts', '.jsx', '.tsx', '.java', '.cpp', '.c', '.go', '.rb', '.md']
CLONE_DIR = "cloned_repo"
VECTOR_STORE_PATH = "vector_store"

def force_remove(path):
    def handle_error(func, path, exc_info):
        os.chmod(path, stat.S_IWRITE)
        func(path)
    shutil.rmtree(path, onerror=handle_error)

def clone_repo(github_url: str) -> str:
    if os.path.exists(CLONE_DIR):
        force_remove(CLONE_DIR)
    
    token = os.getenv("GITHUB_TOKEN")
    if token:
        url_with_token = github_url.replace("https://", f"https://{token}@")
    else:
        url_with_token = github_url

    print(f"Cloning repo...")
    git.Repo.clone_from(url_with_token, CLONE_DIR)
    print(f"Cloned successfully!")
    return CLONE_DIR

def parse_files(repo_path: str) -> list[dict]:
    chunks = []
    repo = Path(repo_path)

    for file_path in repo.rglob("*"):
        if file_path.suffix not in SUPPORTED_EXTENSIONS:
            continue
        if any(part.startswith('.') for part in file_path.parts):
            continue
        if 'node_modules' in file_path.parts:
            continue
        if 'venv' in file_path.parts:
            continue

        try:
            content = file_path.read_text(encoding='utf-8', errors='ignore')
            if not content.strip():
                continue

            relative_path = str(file_path.relative_to(repo))
            file_chunks = get_chunks_for_file(content, relative_path)
            chunks.extend(file_chunks)
        except Exception as e:
            print(f"Skipping {file_path}: {e}")

    print(f"Parsed {len(chunks)} chunks from repo")
    return chunks

def embed_and_store(chunks: list[dict]):
    print("Loading embedding model...")
    model = SentenceTransformer('all-MiniLM-L6-v2')

    texts = [chunk["text"] for chunk in chunks]
    print(f"Embedding {len(texts)} chunks...")
    embeddings = model.encode(texts, show_progress_bar=True)
    embeddings = np.array(embeddings).astype('float32')

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    os.makedirs(VECTOR_STORE_PATH, exist_ok=True)
    faiss.write_index(index, f"{VECTOR_STORE_PATH}/index.faiss")
    
    with open(f"{VECTOR_STORE_PATH}/chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)

    print(f"Stored {len(chunks)} chunks in vector store!")

def ingest(github_url: str):
    print(f"\n Starting ingestion for: {github_url}\n")
    repo_path = clone_repo(github_url)
    chunks = parse_files(repo_path)
    embed_and_store(chunks)
    force_remove(CLONE_DIR)
    print("\n Ingestion complete! Ready to chat.\n")

if __name__ == "__main__":
    test_url = "https://github.com/samhitaprakash/3dPrint"
    ingest(test_url)