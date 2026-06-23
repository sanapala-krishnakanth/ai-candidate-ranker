import streamlit as st
import pandas as pd
import json
import os
from src.config import load_config
from src.jd_parser import get_role_profile
from src.embeddings import EmbeddingEngine
from src.candidate_parser import extract_features
from src.scorer import score_candidate
from src.rationale import generate_rationale

# ------------------- PAGE CONFIG & STYLING -------------------
st.set_page_config(page_title="AI Candidate Ranker", layout="wide", page_icon="🤖")

# Premium Custom CSS
st.markdown("""
    <style>
        /* Main background and text */
        .stApp {
            background-color: #0f172a;
            color: #e2e8f0;
            font-family: 'Inter', sans-serif;
        }
        /* Sidebar styling */
        section[data-testid="stSidebar"] {
            background-color: #1e293b;
            border-right: 1px solid #334155;
        }
        /* Main Container Padding */
        .block-container {
            padding-top: 2rem;
            padding-bottom: 4rem;
        }
        /* Cards/Containers */
        .stContainer, div[data-testid="stVerticalBlock"] {
            background-color: rgba(30, 41, 59, 0.7);
            border: 1px solid #334155;
            border-radius: 16px;
            padding: 24px;
            backdrop-filter: blur(10px);
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
        }
        /* Metric Cards */
        div[data-testid="stMetric"] {
            background-color: #1e293b;
            border: 1px solid #334155;
            border-radius: 12px;
            padding: 20px;
            text-align: center;
            box-shadow: 0 4px 6px rgba(0,0,0,0.2);
        }
        /* Titles */
        h1, h2, h3 {
            color: #f8fafc !important;
            font-weight: 700 !important;
        }
        /* Gradient Text for Main Title */
        .gradient-text {
            background: linear-gradient(to right, #3b82f6, #8b5cf6, #ec4899);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-size: 2.5rem;
            font-weight: 800;
            margin-bottom: 0.5rem;
        }
        /* Buttons */
        .stDownloadButton > button {
            background: linear-gradient(to right, #3b82f6, #6366f1);
            color: white;
            border: none;
            padding: 12px 24px;
            border-radius: 8px;
            font-weight: 600;
            font-size: 16px;
            width: 100%;
            transition: transform 0.2s, box-shadow 0.2s;
            box-shadow: 0 4px 15px rgba(59, 130, 246, 0.3);
        }
        .stDownloadButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(59, 130, 246, 0.4);
            color: white;
        }
        /* Dataframes */
        .stDataFrame {
            border: 1px solid #334155;
            border-radius: 12px;
            overflow: hidden;
        }
        /* Selectbox */
        div[data-baseweb="select"] > div {
            background-color: #1e293b;
            border-color: #334155;
            border-radius: 8px;
        }
        /* Sidebar Headers */
        .sidebar-header {
            color: #818cf8;
            font-weight: 600;
            font-size: 1.1rem;
            margin-bottom: 10px;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
    </style>
""", unsafe_allow_html=True)


# ------------------- SIDEBAR -------------------
with st.sidebar:
    st.markdown("<div class='sidebar-header'>🎯 Target Role Profile</div>", unsafe_allow_html=True)
    role = get_role_profile()
    st.markdown(f"**Role:** {role['role_title']}")
    st.markdown(f"**Experience:** {role['min_years']} - {role['max_years']} years")
    st.markdown(f"**Location:** {role['logistics']['location']}")
    
    st.markdown("---")
    st.markdown("<div class='sidebar-header'>⚙️ Scoring Weights</div>", unsafe_allow_html=True)
    cfg = load_config()
    weights = cfg["scoring_weights"]
    
    weight_df = pd.DataFrame({
        'Component': ['Semantic', 'Skills', 'Experience', 'Behavioral'],
        'Weight': [weights['semantic'], weights['skills_match'], weights['experience_match'], weights['behavioral_signals']]
    })
    st.bar_chart(weight_df.set_index('Component'), use_container_width=True, color="#818cf8")
    
    st.markdown("---")
    st.markdown("<div class='sidebar-header'>🚫 Disqualifiers Checked</div>", unsafe_allow_html=True)
    st.markdown("- Honeypot / Impossible Profiles")
    st.markdown("- Pure Consulting Backgrounds")
    st.markdown("- Inactive Candidates (>90 days)")


# ------------------- MAIN PAGE -------------------
st.markdown("<div class='gradient-text'>AI Candidate Ranking System</div>", unsafe_allow_html=True)
st.markdown("### Intelligent hybrid scoring engine: Semantic Retrieval + Rule-based Judgment + Behavioral Signals")
st.markdown("---")

uploaded_file = st.file_uploader("⬆️ Upload candidate data (JSON or JSONL format)", type=["jsonl", "json"])

if uploaded_file is not None:
    content = uploaded_file.read().decode("utf-8")
    candidates = []
    
    # Smart parsing
    try:
        data = json.loads(content)
        if isinstance(data, list):
            candidates = data
        else:
            candidates = [data]
    except json.JSONDecodeError:
        for line in content.splitlines():
            if line.strip():
                try:
                    candidates.append(json.loads(line))
                except json.JSONDecodeError:
                    continue 

    if not candidates:
        st.error("⚠️ Could not parse any valid candidates from the uploaded file.")
    else:
        # Process candidates
        with st.spinner("⏳ Processing candidates... Embedding and scoring logic is running."):
            engine = EmbeddingEngine(cfg["embedding_model"])
            
            features = []
            texts = []
            
            for cand in candidates:
                feat = extract_features(cand)
                features.append(feat)
                texts.append(feat["text_for_embedding"])
            
            embeddings = engine.encode(texts)
            jd_emb = engine.encode([role["text_for_embedding"]])
            
            similarities = (embeddings @ jd_emb.T).flatten()
            scored = []
            honeypot_count = 0
            
            for idx, feat in enumerate(features):
                sem_score = similarities[idx]
                final_score, breakdown = score_candidate(feat, role, sem_score, cfg)
                
                if feat["is_honeypot"]:
                    honeypot_count += 1
                    
                scored.append({
                    "candidate_id": feat["candidate_id"],
                    "score": final_score,
                    "features": feat,
                    "breakdown": breakdown,
                    "reasoning": generate_rationale(feat, breakdown, role)
                })
                
            scored.sort(key=lambda x: (-x["score"], x["candidate_id"]))
            
            for i, cand in enumerate(scored):
                cand["rank"] = i + 1
                
            df = pd.DataFrame([{
                "Rank": c["rank"],
                "Candidate ID": c["candidate_id"],
                "Score": c["score"],
                "Reasoning": c["reasoning"]
            } for c in scored])

        # ------------------- METRICS DASHBOARD -------------------
        st.markdown("## 📊 Processing Summary")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Processed", len(candidates))
        m2.metric("Top Score", f"{scored[0]['score']:.4f}" if scored else "N/A")
        m3.metric("Honeypots Detected", honeypot_count)
        m4.metric("Avg Candidate Score", f"{sum([c['score'] for c in scored]) / len(scored):.4f}" if scored else "N/A")
        
        st.markdown("---")
        
        # ------------------- RANKED TABLE & DOWNLOAD -------------------
        col_table, col_download = st.columns([4, 1])
        
        with col_table:
            st.markdown("## 🏆 Ranked Shortlist")
            
        with col_download:
            # Create downloadable CSV
            csv = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Download submission_sample.csv",
                data=csv,
                file_name="submission_sample.csv",
                mime="text/csv",
            )
        
        # Configure dataframe to look attractive
        st.dataframe(
            df,
            column_config={
                "Score": st.column_config.ProgressColumn(
                    "Fit Score",
                    help="Hybrid score (0.0 to 1.0)",
                    format="%.4f",
                    min_value=0,
                    max_value=1,
                ),
                "Reasoning": st.column_config.TextColumn(
                    "AI Reasoning",
                    help="Explainable rationale for this rank",
                    width="large"
                )
            },
            hide_index=True,
            use_container_width=True,
            height=400
        )
        
        # ------------------- CANDIDATE INSPECTOR -------------------
        st.markdown("---")
        st.markdown("## 🔍 Candidate Inspector")
        st.markdown("Select a candidate below to view their detailed breakdown and behavioral signals.")
        
        selected_id = st.selectbox("Choose a Candidate ID", [c["candidate_id"] for c in scored])
        
        if selected_id:
            selected_cand = next(c for c in scored if c["candidate_id"] == selected_id)
            feat = selected_cand["features"]
            brk = selected_cand["breakdown"]
            
            st.markdown(f"### Profile: {feat['current_title']}")
            
            col1, col2 = st.columns([1, 2])
            
            with col1:
                st.markdown("#### 👤 Candidate Info")
                st.markdown(f"**Experience:** {feat['total_years_experience']} years")
                st.markdown(f"**Active (Last 90d):** {'✅ Yes' if feat['is_active'] else '❌ No'}")
                st.markdown(f"**Response Rate:** {feat['recruiter_response_rate']*100:.1f}%")
                st.markdown(f"**Notice Period:** {feat['notice_period_days']} days")
                
            with col2:
                st.markdown("#### 📈 Score Breakdown")
                sc1, sc2, sc3, sc4 = st.columns(4)
                sc1.metric("Semantic", f"{brk['sem_score']:.4f}")
                sc2.metric("Skills", f"{brk['skills_score']:.4f}")
                sc3.metric("Experience", f"{brk['exp_score']:.4f}")
                sc4.metric("Behavioral", f"{brk['beh_score']:.4f}")
                
                st.markdown("#### 🛠️ Matched Skills")
                if brk["matched_skills"]:
                    # Use columns to display skills as badges
                    cols = st.columns(4)
                    for i, skill in enumerate(brk["matched_skills"]):
                        cols[i % 4].markdown(f"``{skill}``")
                else:
                    st.warning("No must-have skills matched.")
                    
                st.markdown("#### ⚠️ Concerns & Penalties")
                if brk["concerns"]:
                    for concern in brk["concerns"]:
                        st.error(concern)
                else:
                    st.info("No structural concerns detected.")