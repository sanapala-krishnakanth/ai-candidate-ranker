🤖 AI Candidate Ranking System
A high-performance, CPU-optimized candidate ranking engine that uses hybrid scoring (Semantic Embeddings + Rule-based Judgment + Behavioral Signals) to process a 100,000-candidate pool in seconds. Built for the Redrob Intelligent Candidate Discovery & Ranking Challenge.

🌟 Key Features
Hybrid Scoring Engine: Blends sentence-transformers semantic similarity with deterministic rules (skills coverage, experience band matching, and behavioral platform signals).
Trap & Honeypot Avoidance: Mathematically detects and instantly disqualifies "honeypot" profiles (impossible career dates, 0-month "expert" skills) and heavily downweights pure keyword-stuffers (e.g., Marketing Managers claiming AI skills).
Explainable AI: Generates specific, 1-2 sentence rationales for every candidate's rank deterministically, satisfying the competition's strict anti-hallucination and explainability requirements.
Interactive Sandbox UI: A modern, dark-themed Streamlit dashboard allowing recruiters/organizers to upload sample candidates and visually inspect ranked shortlists and score breakdowns.
Strict Constraint Compliance: Runs entirely offline on CPU within the 5-minute / 16GB limit by separating heavy precomputation (embeddings) from the final ranking step.
🏗️ Architecture
The system uses a two-stage pipeline designed to bypass the 5-minute CPU compute limit:

Precomputation (precompute.py): Runs once locally. Parses 100K candidates, extracts robust features (calculating exact tenure from dates, checking consulting backgrounds), generates all-MiniLM-L6-v2 embeddings, and saves to a single precomputed.pkl file.
Ranking (rank.py): The main submission entrypoint. Loads the pickle, embeds the JD, retrieves top 1000 via inner-product similarity, applies rule-based scoring/penalties, generates rationales, and outputs submission.csv in <10 seconds.
🛠️ Tech Stack
Language: Python 3.10+
AI/ML: sentence-transformers, faiss-cpu, numpy
Data Processing: pandas
UI/Sandbox: streamlit
Configuration: PyYAML
🚀 Setup & Execution
1. Local Environment Setup
# Clone the repositorygit clone https://github.com/sanapala-krishnakanth/ai-candidate-ranker.gitcd ai-candidate-ranker# Create and activate virtual environmentpython -m venv venvsource venv/bin/activate  # On Windows: venv\Scripts\activate# Install dependenciespip install -r requirements.txt
2. Place Data
Place the hackathon-provided candidates.jsonl.gz file into the data/ folder.

3. Generate 100K Submission CSV (CLI)
Run the main ranking pipeline. Note: The first run will automatically trigger precomputation (~3-5 minutes). Subsequent runs take <10 seconds.
python -m src.rank --candidates data/candidates.jsonl.gz --out submission.csv
Validate your output:
bash:
python validate_submission.py submission.csv
4. Run the Interactive Sandbox UI (Streamlit)
To test the ranking engine visually on a small sample (e.g., sample_candidates.json):
streamlit run app.py
Navigate to http://localhost:8501 in your browser to upload files, view ranked tables, and drill down into candidate score breakdowns.
📁 Repository Structure:
ai-candidate-ranker/
├── app.py                     # Streamlit web UI (for the mandatory Sandbox link)
├── config.yaml                # Scoring weights, model names, top-K limits
├── requirements.txt           # Python dependencies
├── data/                      # Place candidates.jsonl.gz here
├── src/
│   ├── config.py              # Loads config.yaml
│   ├── jd_parser.py           # Parses JD into structured requirements
│   ├── candidate_parser.py    # Parses JSONL, calculates exact tenure, detects honeypots
│   ├── embeddings.py          # Handles sentence-transformer embedding logic
│   ├── scorer.py              # Hybrid scoring (Semantic + Skills + Behavior + Penalties)
│   ├── rationale.py           # Generates the 1-2 sentence human-readable reasoning
│   ├── precompute.py          # Offline step: parses 100K candidates & builds embedding index
│   └── rank.py                # CLI entrypoint: loads index, scores, outputs submission.csv
└── validate_submission.py     # Redrob validator script
