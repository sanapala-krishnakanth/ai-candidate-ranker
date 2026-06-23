import gzip
import json
import pickle
import os
import numpy as np
from tqdm import tqdm
from src.config import load_config
from src.candidate_parser import extract_features
from src.embeddings import EmbeddingEngine

def is_file_gzipped(filepath):
    """Check magic bytes to see if file is actually gzipped."""
    with open(filepath, 'rb') as f:
        magic = f.read(2)
    return magic == b'\x1f\x8b'

def run_precompute(candidates_path, output_path):
    print("Loading config and model...")
    cfg = load_config()
    engine = EmbeddingEngine(cfg["embedding_model"])
    
    print(f"Reading candidates from {candidates_path}...")
    features = []
    texts = []
    
    # Smart detection of gzip vs plain text
    open_func = gzip.open if is_file_gzipped(candidates_path) else open
    
    with open_func(candidates_path, "rt", encoding="utf-8") as f:
        for line in tqdm(f, desc="Parsing candidates"):
            if not line.strip(): continue
            try:
                cand = json.loads(line)
                feat = extract_features(cand)
                features.append(feat)
                texts.append(feat["text_for_embedding"])
            except json.JSONDecodeError:
                print(f"Skipping malformed line: {line[:50]}...")
            
    print(f"Embedding {len(texts)} candidates...")
    embeddings = engine.encode(texts)
    
    print(f"Saving precomputed data to {output_path}...")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "wb") as f:
        pickle.dump({
            "features": features,
            "embeddings": embeddings
        }, f)
        
    print("Precomputation complete.")