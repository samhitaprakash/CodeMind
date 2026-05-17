import os
import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi
from dotenv import load_dotenv

load_dotenv()
os.environ["HF_TOKEN"] = os.getenv("HF_TOKEN", "")

VECTOR_STORE_PATH = "vector_store"

_model = None
_index = None
_chunks = None
_reranker = None
_bm25 = None

def load_resources():
    global _model, _index, _chunks, _reranker, _bm25
    if _model is None:
        print("Loading model and index...")
        _model = SentenceTransformer('all-MiniLM-L6-v2')
        _index = faiss.read_index(f"{VECTOR_STORE_PATH}/index.faiss")
        with open(f"{VECTOR_STORE_PATH}/chunks.pkl", "rb") as f:
            _chunks = pickle.load(f)
        
        print("Loading reranker...")
        _reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-12-v2')        
        print("Building BM25 index...")
        tokenized_chunks = [chunk['text'].lower().split() for chunk in _chunks]
        _bm25 = BM25Okapi(tokenized_chunks)
        
        print("Ready!")

def reload_resources():
    global _model, _index, _chunks, _reranker, _bm25
    print("Reloading index with new repo...")
    _index = faiss.read_index(f"{VECTOR_STORE_PATH}/index.faiss")
    with open(f"{VECTOR_STORE_PATH}/chunks.pkl", "rb") as f:
        _chunks = pickle.load(f)
    
    print("Rebuilding BM25 index...")
    tokenized_chunks = [chunk['text'].lower().split() for chunk in _chunks]
    _bm25 = BM25Okapi(tokenized_chunks)
    print("Reloaded!")

def retrieve(query: str, top_k: int = 5) -> list[dict]:
    load_resources()
    
    # Stage 1a: Vector search
    query_vector = _model.encode([query])
    query_vector = np.array(query_vector).astype('float32')
    distances, indices = _index.search(query_vector, min(top_k * 2, len(_chunks)))
    
    vector_results = {}
    for i, idx in enumerate(indices[0]):
        if idx == -1:
            continue
        vector_results[int(idx)] = {
            'vector_score': 1.0 / (1.0 + distances[0][i]),
            'chunk': _chunks[idx].copy()
        }
    
    # Stage 1b: BM25 keyword search
    query_tokens = query.lower().split()
    bm25_scores = _bm25.get_scores(query_tokens)
    
    bm25_results = {}
    top_bm25_indices = np.argsort(bm25_scores)[::-1][:min(top_k * 2, len(_chunks))]
    for idx in top_bm25_indices:
        if bm25_scores[idx] > 0:
            bm25_results[int(idx)] = {
                'bm25_score': bm25_scores[idx],
                'chunk': _chunks[idx].copy()
            }
    
    # Stage 1c: Combine results (hybrid fusion)
    combined = {}
    
    for idx, result in vector_results.items():
        combined[idx] = {
            'vector_score': result['vector_score'],
            'bm25_score': 0,
            'chunk': result['chunk']
        }
    
    for idx, result in bm25_results.items():
        if idx in combined:
            combined[idx]['bm25_score'] = result['bm25_score']
        else:
            combined[idx] = {
                'vector_score': 0,
                'bm25_score': result['bm25_score'],
                'chunk': result['chunk']
            }
    
    # Normalize and combine scores
    candidates = []
    max_vector = max([v['vector_score'] for v in combined.values()]) + 1e-8
    max_bm25 = max([v['bm25_score'] for v in combined.values()]) + 1e-8
    
    for idx, scores in combined.items():
        vector_norm = scores['vector_score'] / max_vector
        bm25_norm = scores['bm25_score'] / max_bm25
        hybrid_score = 0.5 * vector_norm + 0.5 * bm25_norm
        
        chunk = scores['chunk'].copy()
        chunk['hybrid_score'] = hybrid_score
        candidates.append(chunk)
    
    # Stage 2: Rerank top candidates
    if len(candidates) > 0:
        texts = [c['text'] for c in candidates]
        rerank_scores = _reranker.predict([[query, text] for text in texts])
        
        for i, score in enumerate(rerank_scores):
            candidates[i]['rerank_score'] = float(score)
        
        candidates.sort(key=lambda x: x['rerank_score'], reverse=True)
        candidates = candidates[:top_k]
    
    return candidates