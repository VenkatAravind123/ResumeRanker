import json
import os
import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import time
from datetime import datetime

JD_PATH = r"datasets\[PUB] India_runs_data_and_ai_challenge\India_runs_data_and_ai_challenge\job_description.docx.txt"
PRECOMPUTE_DIR = "precomputed_data"
OUTPUT_FILE = "gravity_coder.csv"

# Keywords based on JD
VECTOR_DBS = ["pinecone", "weaviate", "qdrant", "milvus", "opensearch", "elasticsearch", "faiss"]
EMBEDDINGS = ["sentence-transformers", "openai embeddings", "bge", "e5", "embeddings", "retrieval"]
EVALUATION = ["ndcg", "mrr", "map", "a/b test", "evaluation", "offline-to-online"]
CONSULTING_FIRMS = ["tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini"]

def load_jd_text():
    with open(JD_PATH, "r", encoding="utf-8") as f:
        return f.read()

def generate_reasoning(row, semantic_score, rules_score):
    """Generate dynamic reasoning based on candidate's extracted facts."""
    reasons = []
    
    yoe = row['years_of_experience']
    reasons.append(f"Senior AI Engineer profile with {yoe} years of experience.")
    
    # Check skills/history for core requirements
    skills = row['all_skills_str']
    has_vector_db = any(db in skills for db in VECTOR_DBS)
    has_embeddings = any(emb in skills for emb in EMBEDDINGS)
    has_python = "python" in skills
    
    if has_vector_db and has_embeddings:
        reasons.append("Strong production experience with embeddings and vector databases, matching core JD requirements.")
    elif has_vector_db or has_embeddings:
        reasons.append("Demonstrates applied ML background with retrieval systems.")
    
    # Check consulting only
    companies = row['all_companies_str']
    if any(firm in companies for firm in CONSULTING_FIRMS) and not has_vector_db:
        # If they are from consulting and missing core skills, they shouldn't be rank 1 anyway, but just in case
        reasons.append("Note: Background heavily leans toward consulting.")
        
    # Notice period
    if row['notice_period_days'] <= 30:
        reasons.append(f"Ideal notice period ({row['notice_period_days']} days).")
    
    # Location
    loc = row['location'].lower()
    if 'pune' in loc or 'noida' in loc or row['willing_to_relocate']:
        reasons.append("Location requirement satisfied.")
        
    # Engagement
    if row['recruiter_response_rate'] > 0.5:
        reasons.append("Highly engaged on platform.")
        
    # Combine into 1-2 sentences
    final_reasoning = " ".join(reasons)
    
    # Ensure it's not too long and sounds natural
    return final_reasoning.strip()

def calculate_heuristic_score(row):
    """Calculate rule-based score modifier based on JD constraints."""
    score = 0.0
    
    # 1. Experience (5-9 years ideal)
    yoe = row['years_of_experience']
    if 5 <= yoe <= 9:
        score += 0.2
    elif 4 <= yoe < 5 or 9 < yoe <= 12:
        score += 0.1
    elif yoe < 2 or yoe > 15:
        score -= 0.2 # Penalize too junior or too senior
        
    # 2. Hard Requirements
    skills = row['all_skills_str']
    if "python" in skills:
        score += 0.05
    if any(db in skills for db in VECTOR_DBS):
        score += 0.15
    if any(emb in skills for emb in EMBEDDINGS):
        score += 0.15
    if any(ev in skills for ev in EVALUATION):
        score += 0.1
        
    # 3. Penalties
    # Pure consulting penalty (naive check: if all they mention are consulting firms)
    companies = row['all_companies_str']
    if companies and all(firm in companies for firm in CONSULTING_FIRMS) and len(companies.split()) < 10:
        score -= 0.3
        
    # Langchain only (framework enthusiast)
    if "langchain" in skills and not any(emb in skills for emb in EMBEDDINGS):
        score -= 0.2
        
    # 4. Behavioral / Engagement
    rr = row['recruiter_response_rate']
    if pd.isna(rr): rr = 0.0
    
    if rr < 0.2:
        score -= 0.2 # Penalty for low response rate
    elif rr > 0.8:
        score += 0.1
        
    # Active date (if not active in last 180 days, penalize)
    last_active = row['last_active_date']
    try:
        if isinstance(last_active, str) and last_active:
            la_date = datetime.strptime(last_active, "%Y-%m-%d")
            days_inactive = (datetime(2024, 7, 1) - la_date).days # Assume current date is around competition
            if days_inactive > 180:
                score -= 0.4
    except:
        pass
        
    # Notice period
    np_days = row['notice_period_days']
    if pd.isna(np_days): np_days = 90
    if np_days <= 30:
        score += 0.05
    elif np_days >= 90:
        score -= 0.1
        
    return score

def main():
    print("Starting fast online ranking phase...")
    start_time = time.time()
    
    # 1. Load Data
    print("Loading precomputed data...")
    faiss_path = os.path.join(PRECOMPUTE_DIR, "candidates.index")
    meta_path = os.path.join(PRECOMPUTE_DIR, "metadata.parquet")
    
    index = faiss.read_index(faiss_path)
    df = pd.read_parquet(meta_path)
    
    # 2. Embed JD
    print("Loading model and embedding JD...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    jd_text = load_jd_text()
    # Summarize JD slightly for better embedding match (focus on requirements)
    jd_query = "Senior AI Engineer. 5 to 9 years experience. Applied ML roles at product companies. Shipped end-to-end ranking, search, or recommendation system. Retrieval, hybrid search, dense embeddings, vector databases like Pinecone, Weaviate, FAISS. Evaluation offline NDCG online AB testing. Strong Python."
    
    jd_emb = model.encode([jd_query], convert_to_numpy=True)
    faiss.normalize_L2(jd_emb)
    
    # 3. Search
    print("Performing semantic search...")
    k_retrieve = 1000 # Retrieve top 1000 to rerank
    D, I = index.search(jd_emb, k_retrieve)
    
    # 4. Rerank
    print("Reranking candidates...")
    results = []
    
    for i in range(k_retrieve):
        idx = I[0][i]
        semantic_score = float(D[0][i])
        row = df.iloc[idx]
        
        # Calculate heuristic modifiers
        heuristic_score = calculate_heuristic_score(row)
        
        # Combine (weights can be tuned)
        final_score = (semantic_score * 0.6) + (heuristic_score * 0.4)
        
        results.append({
            'candidate_id': row['candidate_id'],
            'semantic_score': semantic_score,
            'heuristic_score': heuristic_score,
            'final_score': final_score,
            'row_data': row
        })
        
    # Sort by final score descending
    results.sort(key=lambda x: x['final_score'], reverse=True)
    
    # 5. Format Top 100
    print("Generating reasoning and formatting output...")
    top_100 = results[:100]
    
    output_rows = []
    for rank, res in enumerate(top_100, start=1):
        reasoning = generate_reasoning(res['row_data'], res['semantic_score'], res['heuristic_score'])
        output_rows.append({
            'candidate_id': res['candidate_id'],
            'rank': rank,
            'score': round(res['final_score'], 4),
            'reasoning': reasoning
        })
        
    # 6. Save
    out_df = pd.DataFrame(output_rows)
    out_df.to_csv(OUTPUT_FILE, index=False)
    print(f"Done! Top 100 ranked candidates saved to {OUTPUT_FILE}")
    print(f"Total time elapsed: {time.time() - start_time:.2f} seconds")

if __name__ == "__main__":
    main()
