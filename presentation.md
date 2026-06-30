# Intelligent Candidate Discovery & Ranking
## AI-Native Candidate Matching at Scale
**Team:** Gravity Coder

---

## 1. The Challenge
We were tasked with finding the absolute top 100 Senior AI Engineers out of a massive pool of 100,000 candidates.

**Key Constraints:**
- Highly strict compute limits (5 minutes, CPU-only, ≤16GB RAM) during the ranking phase.
- No external network calls (No hosted LLM APIs like OpenAI or Gemini).
- Must avoid "Keyword Stuffers" and "Framework Enthusiasts."
- Must incorporate behavioral signals (activity, recruiter response rate).

---

## 2. Our Approach: The Two-Phase Architecture
To achieve deep semantic understanding while adhering to the 5-minute CPU constraint, we designed an Offline/Online split architecture.

### Phase 1: Offline Precomputation (Heavy Lifting)
- We flattened the complex JSON profiles (experience, headline, skills) into coherent text paragraphs.
- We used `all-MiniLM-L6-v2`, a fast local sentence-transformer, to generate dense mathematical vector embeddings for all 100,000 candidates.
- We stored these embeddings in a highly optimized **FAISS Vector Index** alongside a lightweight metadata file containing behavioral signals and hard-skill flags.

### Phase 2: Online Ranking (Fast Execution)
This is the script that executes in under 5 minutes on a CPU:
1. **Instantly loads** the FAISS index.
2. **Embeds the Job Description** on the fly.
3. **Retrieves the top 1000** candidates based purely on semantic vector distance (Cosine Similarity).
4. **Applies Heuristic Re-ranking:** A custom rules engine modifies the semantic score by penalizing candidates who haven't logged in recently, lack production embedding experience, or are "pure consulting" without product history.
5. **Generates Reasoning:** Dynamically constructs the 1-2 sentence justification using the candidate's actual extracted metadata, ensuring zero hallucination.

---

## 3. Why This Architecture?

**Speed vs. Intelligence Trade-off:**
Running a massive LLM on 100,000 candidates is impossible in 5 minutes on a CPU. Relying purely on keyword matching (BM25) misses the "Tier 5" candidates who write in plain language but possess the exact required skills. 

By precomputing the semantic understanding (embeddings) and combining it with rapid algorithmic filtering at runtime, we achieved the intelligence of an AI search with the speed of a database query.

**Defense Against Traps:**
- *Keyword Stuffers:* Are caught by our heuristic rules that check for realistic years of experience and penalize profiles with high buzzword density but low actual product experience.
- *Inactive Candidates:* Are heavily penalized using the `redrob_signals` (e.g., deducting points for `last_active_date` > 180 days or low `recruiter_response_rate`).

---

## 4. Conclusion
We built a system that ranks candidates the way a great recruiter would—using semantic meaning to understand capability, and behavioral signals to understand availability.

The result is a highly scalable, lightning-fast ranking engine capable of surfacing the top 1% of talent in minutes without relying on expensive, slow API calls.
