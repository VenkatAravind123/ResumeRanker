# Gravity Coder - India Runs Hackathon Submission

This repository contains an ultra-fast, two-phase Semantic Matching Engine designed to rank 100,000 candidate profiles in under 5 minutes on a standard CPU.

## Architecture Overview
Our system is split into two distinct phases to ensure maximum speed at runtime:
1. **Offline Precomputation**: Flattens JSON data, generates 384-dimensional dense vectors using `all-MiniLM-L6-v2`, and saves the vectors to a highly optimized **FAISS** index.
2. **Online Runtime Engine**: Instantly loads the FAISS index to retrieve the top 1,000 semantic matches. It then passes these matches through a custom **Heuristic Engine** that applies mathematical penalties (for negative signals like platform inactivity) and bonuses (for positive signals) to generate the final Top 100 ranking.

---

## Instructions for Judges: How to Run the Code

### 1. Environment Setup
First, ensure you have Python 3.10+ installed. Clone this repository and set up a virtual environment:

```bash
# Create a virtual environment
python -m venv venv

# Activate the virtual environment (Windows)
.\venv\Scripts\activate
# OR for Mac/Linux: source venv/bin/activate

# Install the required dependencies
pip install -r requirements.txt
```

*(Note: Make sure the massive 500MB `datasets/` folder provided by the hackathon is placed in the root directory before running).*

### 2. Phase 1: Precomputation (The Intelligence Layer)
Because the `FAISS` database and `Parquet` metadata files are too large for GitHub, you must generate them locally. 

Run the offline precomputation script:
```bash
python src/precompute.py
```
*This step handles the heavy AI workloads (vector embeddings). It will take approximately 60-90 minutes depending on your CPU. Do not stop the script until it says "Precomputation complete!".*

### 3. Phase 2: Runtime Execution (The 5-Minute Engine)
Once precomputation is finished, run the blazing-fast runtime engine:
```bash
python src/ranker.py
```
*This script will load the FAISS database, run the heuristic scoring, generate factual reasoning strings, and export the final top 100 candidates to `team_antigravity.csv` in **under 20 seconds**.*
