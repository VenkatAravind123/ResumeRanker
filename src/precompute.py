import json
import os
import gzip
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import time
from tqdm import tqdm

CANDIDATES_PATH = r"datasets\[PUB] India_runs_data_and_ai_challenge\India_runs_data_and_ai_challenge\candidates.jsonl"
OUTPUT_DIR = "precomputed_data"

def extract_text_from_candidate(c):
    """Flatten candidate profile into a single coherent text string for embedding."""
    profile = c.get("profile", {})
    text_parts = []
    
    # Core identity
    text_parts.append(f"Candidate is a {profile.get('current_title', 'professional')} with {profile.get('years_of_experience', 0)} years of experience.")
    text_parts.append(f"Headline: {profile.get('headline', '')}")
    text_parts.append(f"Summary: {profile.get('summary', '')}")
    
    # Career history (titles and companies)
    history = c.get("career_history", [])
    if history:
        roles = []
        for h in history:
            roles.append(f"{h.get('title', '')} at {h.get('company', '')} in {h.get('industry', '')}")
        text_parts.append("Career History: " + "; ".join(roles))
        
    # Skills (top skills by endorsements)
    skills = c.get("skills", [])
    if skills:
        sorted_skills = sorted(skills, key=lambda x: x.get('endorsements', 0), reverse=True)
        top_skills = [s['name'] for s in sorted_skills[:10]]
        text_parts.append("Top Skills: " + ", ".join(top_skills))
        
    return " ".join(text_parts).replace("\n", " ").strip()

def extract_metadata(c):
    """Extract metadata for rule-based scoring during online phase."""
    profile = c.get("profile", {})
    signals = c.get("redrob_signals", {})
    
    # Get recent/current titles to check against JD
    current_title = profile.get("current_title", "").lower()
    
    meta = {
        "candidate_id": c.get("candidate_id"),
        "years_of_experience": profile.get("years_of_experience", 0),
        "current_title": current_title,
        "location": profile.get("location", ""),
        "country": profile.get("country", ""),
        "recruiter_response_rate": signals.get("recruiter_response_rate", 0.0),
        "last_active_date": signals.get("last_active_date", ""),
        "notice_period_days": signals.get("notice_period_days", 90),
        "github_activity_score": signals.get("github_activity_score", -1),
        "open_to_work_flag": signals.get("open_to_work_flag", False),
        "willing_to_relocate": signals.get("willing_to_relocate", False)
    }
    
    # Extract string of all skills to easily do keyword checks later
    skills = c.get("skills", [])
    meta["all_skills_str"] = " ".join([s['name'].lower() for s in skills])
    
    # Extract history string for checking "product company" vs "consulting"
    history = c.get("career_history", [])
    meta["all_companies_str"] = " ".join([h.get('company', '').lower() for h in history])
    
    return meta

def main():
    print("Starting precomputation...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Load model (this runs on CPU or GPU if available, but for precompute it's fine)
    print("Loading SentenceTransformer model...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    texts = []
    metadata_list = []
    
    print(f"Reading candidates from {CANDIDATES_PATH}...")
    
    # Process line by line to save memory
    with open(CANDIDATES_PATH, "r", encoding="utf-8") as f:
        for line in tqdm(f, total=100000):
            if not line.strip():
                continue
            c = json.loads(line)
            
            # Extract
            text = extract_text_from_candidate(c)
            meta = extract_metadata(c)
            
            texts.append(text)
            metadata_list.append(meta)
            
            # For testing/dev, if you want to stop early uncomment below:
            # if len(texts) >= 1000: break
            
    print(f"Loaded {len(texts)} candidates.")
    
    print("Generating embeddings... (this may take 10-20 minutes on CPU)")
    start_time = time.time()
    # Encode in batches
    embeddings = model.encode(texts, batch_size=256, show_progress_bar=True, convert_to_numpy=True)
    print(f"Embeddings generated in {time.time() - start_time:.2f} seconds.")
    
    # Normalize for cosine similarity via inner product
    faiss.normalize_L2(embeddings)
    
    print("Building FAISS index...")
    d = embeddings.shape[1]
    index = faiss.IndexFlatIP(d)
    index.add(embeddings)
    
    faiss_path = os.path.join(OUTPUT_DIR, "candidates.index")
    faiss.write_index(index, faiss_path)
    print(f"Saved FAISS index to {faiss_path}")
    
    print("Saving metadata...")
    df = pd.DataFrame(metadata_list)
    meta_path = os.path.join(OUTPUT_DIR, "metadata.parquet")
    df.to_parquet(meta_path, index=False)
    print(f"Saved metadata to {meta_path}")
    
    print("Precomputation complete!")

if __name__ == "__main__":
    main()
