def get_role_profile():
    # Hardcoded based on the provided JD to save LLM calls at runtime.
    return {
        "role_title": "Senior AI Engineer",
        "min_years": 5,
        "max_years": 9,
        "must_have_skills": ["python", "embeddings", "retrieval", "vector database", "evaluation", "ranking"],
        "nice_to_have_skills": ["fine-tuning", "learning-to-rank", "distributed systems", "nlp"],
        "text_for_embedding": "Senior AI Engineer. 5-9 years experience. Production experience with embeddings-based retrieval systems, vector databases, strong Python, designing evaluation frameworks for ranking systems. Nice to have LLM fine-tuning, learning-to-rank. Disqualifiers: pure research, no prod deployment, only LangChain experience, title-chasers, pure consulting firms.",
        "logistics": {
            "location": "Pune/Noida, India (Hybrid)",
            "notice_period_max": 30
        }
    }