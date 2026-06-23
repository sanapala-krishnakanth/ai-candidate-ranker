import argparse
import pickle
import os
import pandas as pd
import numpy as np
from src.config import load_config
from src.jd_parser import get_role_profile
from src.embeddings import EmbeddingEngine
from src.scorer import score_candidate
from src.rationale import generate_rationale

def main():
    parser = argparse.ArgumentParser(description="Rank candidates against JD")
    parser.add_argument("--candidates", type=str, required=True, help="Path to candidates.jsonl or .jsonl.gz")
    parser.add_argument("--out", type=str, default="submission.csv", help="Output CSV path")
    parser.add_argument("--precomputed", type=str, default="data/precomputed.pkl", help="Path to precomputed data")
    args = parser.parse_args()
    
    cfg = load_config()
    
    # Ensure precomputed file exists
    if not os.path.exists(args.precomputed):
        print("Precomputed data not found. Running precomputation first...")
        from src.precompute import run_precompute
        run_precompute(args.candidates, args.precomputed)
        
    # Load precomputed data
    print("Loading precomputed data...")
    with open(args.precomputed, "rb") as f:
        data = pickle.load(f)
        
    features = data["features"]
    embeddings = data["embeddings"]
    
    # Load model and JD
    print("Loading embedding model and JD...")
    engine = EmbeddingEngine(cfg["embedding_model"])
    role_profile = get_role_profile()
    
    # Embed JD
    jd_emb = engine.encode([role_profile["text_for_embedding"]])
    
    # Retrieve top-K
    print(f"Retrieving top {cfg['top_k_retrieval']} candidates...")
    similarities = np.dot(embeddings, jd_emb.T).flatten()
    top_k_indices = np.argsort(similarities)[-cfg["top_k_retrieval"]:][::-1]
    
    # Score candidates
    print("Scoring and ranking...")
    scored = []
    for idx in top_k_indices:
        feat = features[idx]
        sem_score = similarities[idx]
        final_score, breakdown = score_candidate(feat, role_profile, sem_score, cfg)
        
        scored.append({
            "candidate_id": feat["candidate_id"],
            "score": final_score,
            "features": feat,
            "breakdown": breakdown
        })
        
    # Sort by score descending
    scored.sort(key=lambda x: x["score"], reverse=True)
    
    # Take top 100
    top_100 = scored[:100]
    
    # Generate output
    print("Generating rationale and writing CSV...")
    rows = []
    for i, cand in enumerate(top_100):
        rank = i + 1
        reasoning = generate_rationale(cand["features"], cand["breakdown"], role_profile)
        rows.append({
            "candidate_id": cand["candidate_id"],
            "rank": rank,
            "score": round(cand["score"], 4),
            "reasoning": reasoning
        })
        
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f"Submission saved to {args.out}")

if __name__ == "__main__":
    main()