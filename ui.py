"""Streamlit interface for the local maritime resume matching prototype."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import streamlit as st
from src.config import JOB_DESCRIPTIONS
from src.ranker import RankerEngine

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Maritime AI | Recruitment Intelligence",
    page_icon="⚓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# DARK MARITIME THEME (Flush-left to prevent Markdown bugs)
# =========================================================

st.markdown("""
<style>
/* Global Font and Colors */
html, body, [class*="css"] {
background-color: #020617;
color: #f8fafc;
font-family: 'Inter', -apple-system, sans-serif;
}

/* Hide Streamlit Branding */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

/* Custom Hero Banner */
.hero-banner {
background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
padding: 30px;
border-radius: 12px;
border: 1px solid #334155;
margin-bottom: 24px;
box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
}

.hero-title {
font-size: 2.2rem;
font-weight: 800;
background: linear-gradient(90deg, #38bdf8, #818cf8);
-webkit-background-clip: text;
-webkit-text-fill-color: transparent;
margin: 0 0 10px 0;
}

/* Candidate Card Styling */
.cand-card {
background-color: #0f172a;
border: 1px solid #1e293b;
border-radius: 10px;
padding: 20px;
margin-bottom: 10px;
}

.cand-name {
font-size: 1.4rem;
font-weight: 700;
color: #e2e8f0;
margin-bottom: 4px;
}

/* Skill Badges */
.badge-match {
background-color: rgba(34, 197, 94, 0.1);
color: #4ade80;
border: 1px solid rgba(34, 197, 94, 0.2);
padding: 4px 10px;
border-radius: 15px;
font-size: 0.85rem;
margin: 2px;
display: inline-block;
font-weight: 500;
}

.badge-miss {
background-color: rgba(239, 68, 68, 0.1);
color: #f87171;
border: 1px solid rgba(239, 68, 68, 0.2);
padding: 4px 10px;
border-radius: 15px;
font-size: 0.85rem;
margin: 2px;
display: inline-block;
font-weight: 500;
}

/* Score Colors */
.score-high { color: #4ade80; font-weight: 800; font-size: 1.5rem; }
.score-mid { color: #fbbf24; font-weight: 800; font-size: 1.5rem; }
.score-low { color: #f87171; font-weight: 800; font-size: 1.5rem; }
</style>
""", unsafe_allow_html=True)

# =========================================================
# HELPERS
# =========================================================

def get_score_class(score):
    if score >= 75: return "score-high"
    if score >= 50: return "score-mid"
    return "score-low"

def safe_job_text(role_data):
    text = ""
    for v in role_data.values():
        if isinstance(v, str):
            text += " " + v
        elif isinstance(v, list):
            text += " " + " ".join(map(str, v))
    return text

# =========================================================
# ENGINE INITIALIZATION
# =========================================================

@st.cache_resource
def load_engine():
    return RankerEngine()

engine = load_engine()

if "results" not in st.session_state:
    st.session_state.results = []
if "shortlist" not in st.session_state:
    st.session_state.shortlist = []

# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:
    st.markdown("## ⚓ Maritime AI")
    st.caption("Local semantic matching prototype")
    st.divider()

    st.markdown("### 🎯 1. Target Position")
    selected_role = st.selectbox(
        "Select Role", 
        list(JOB_DESCRIPTIONS.keys()),
        label_visibility="collapsed"
    )
    
    st.markdown("### 📂 2. Candidate Resumes")
    uploaded = st.file_uploader(
        "Upload Resumes (PDF)", 
        type=["pdf"], 
        accept_multiple_files=True,
        label_visibility="collapsed"
    )
    
    st.markdown("### ⚙️ 3. Similarity Filter")
    min_score = st.slider(
        "Minimum similarity score", 
        0, 100, 50, 
        format="%d%%"
    )
    
    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        if st.button("🚀 Analyze", type="primary", use_container_width=True):
            if uploaded and selected_role:
                if len(uploaded) > 10:
                    st.error("Upload no more than 10 PDFs at a time.")
                elif any(f.size > 10 * 1024 * 1024 for f in uploaded):
                    st.error("Each PDF must be 10 MiB or smaller.")
                elif sum(f.size for f in uploaded) > 50 * 1024 * 1024:
                    st.error("The upload batch must be 50 MiB or smaller.")
                elif any(not f.getvalue().startswith(b"%PDF-") for f in uploaded):
                    st.error("One or more uploaded files are not valid PDFs.")
                else:
                    with st.spinner("Comparing the uploaded PDFs with the selected role…"):
                        role_data = JOB_DESCRIPTIONS[selected_role]
                        with TemporaryDirectory(prefix="maritime-ranker-") as temp_dir:
                            paths = []
                            for index, file in enumerate(uploaded, start=1):
                                path = Path(temp_dir) / f"candidate-{index:02d}.pdf"
                                path.write_bytes(file.getvalue())
                                paths.append(path)
                            try:
                                st.session_state.results = engine.rank_resumes(
                                    paths,
                                    safe_job_text(role_data),
                                    role_data.get("keywords", []),
                                )
                            except ValueError as exc:
                                st.error(str(exc))
                    if st.session_state.results:
                        st.rerun()
            else:
                st.warning("Please upload resumes and select a role.")
                
    with col2:
        if st.button("🗑 Reset", use_container_width=True):
            st.session_state.results = []
            st.session_state.shortlist = []
            st.rerun()

# =========================================================
# MAIN CONTENT
# =========================================================

if not st.session_state.results:
    # WELCOME SCREEN
    st.markdown("""
    <div style="text-align: center; padding: 100px 20px;">
        <h1 style="font-size: 4rem; margin-bottom: 10px;">⚓</h1>
        <h1 class="hero-title">Maritime AI Ranker</h1>
            <p style="color: #94a3b8; font-size: 1.2rem; max-width: 600px; margin: 0 auto;">
            Local prototype for comparing role descriptions with PDF text. Use the similarity score as a review aid, not as a hiring decision.
        </p>
    </div>
    """, unsafe_allow_html=True)

else:
    # FILTER RESULTS
    filtered = [r for r in st.session_state.results if r["score"] >= min_score]

    # HERO DASHBOARD
    st.markdown(f"""
    <div class="hero-banner">
        <h1 class="hero-title">Pipeline: {selected_role}</h1>
        <p style="color: #94a3b8; margin: 0;">Semantic Analysis Complete</p>
    </div>
    """, unsafe_allow_html=True)

    # TOP LEVEL METRICS
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Analyzed", len(st.session_state.results))
    m2.metric("Above Filter", len(filtered))
    
    top_score_val = f"{filtered[0]['score']}%" if filtered else "N/A"
    m3.metric("Top Similarity", top_score_val)
    m4.metric("Shortlisted", len(st.session_state.shortlist))

    st.caption("Similarity is a ranking aid, not a probability or hiring recommendation.")
    st.divider()

    # TABS
    tab1, tab2, tab3 = st.tabs(["📊 Leaderboard", "🔍 Deep Inspector", "⭐ Shortlist"])

    # =====================================================
    # TAB 1: LEADERBOARD
    # =====================================================
    with tab1:
        if not filtered:
            st.warning("⚠️ No candidates met the minimum score threshold. Try lowering the slider in the sidebar.")
        else:
            for idx, cand in enumerate(filtered):
                sc_class = get_score_class(cand["score"])
                
                # Format Badges
                matched_html = "".join([f"<span class='badge-match'>✓ {s}</span>" for s in cand.get("matched_skills", [])])
                missing_html = "".join([f"<span class='badge-miss'>✗ {s}</span>" for s in cand.get("missing_skills", [])])
                if not missing_html: missing_html = "<span class='badge-match'>✓ All Key Skills Detected</span>"

                # Render Card
                with st.container():
                    col_info, col_score, col_action = st.columns([5, 2, 2])
                    
                    with col_info:
                        st.markdown(f"""
                        <div class="cand-name">#{idx+1} {cand['name']}</div>
                        <div style="color: #64748b; font-size: 0.9rem; margin-bottom: 8px;">📄 {cand['filename']}</div>
                        <div style="margin-bottom: 4px;">{matched_html}</div>
                        <div>{missing_html}</div>
                        """, unsafe_allow_html=True)
                        
                    with col_score:
                        st.markdown(f"<div class='{sc_class}' style='text-align: right; margin-top: 10px;'>{cand['score']}%</div>", unsafe_allow_html=True)
                        st.progress(cand['score'] / 100.0)
                        
                    with col_action:
                        st.write("") # Spacing
                        st.write("")
                        # Shortlist Button
                        is_shortlisted = any(c['filename'] == cand['filename'] for c in st.session_state.shortlist)
                        if is_shortlisted:
                            st.button("✅ Shortlisted", key=f"btn_{idx}", disabled=True, use_container_width=True)
                        else:
                            if st.button("⭐ Add to Shortlist", key=f"btn_{idx}", type="primary", use_container_width=True):
                                st.session_state.shortlist.append(cand)
                                st.rerun()
                                
                    st.markdown("<hr style='border-color: #1e293b;'>", unsafe_allow_html=True)

    # =====================================================
    # TAB 2: INSPECTOR
    # =====================================================
    with tab2:
        if not filtered:
            st.info("No candidates available to inspect.")
        else:
            names = [f"#{i+1} — {c['name']} ({c['score']}%)" for i, c in enumerate(filtered)]
            selected = st.selectbox("Select a candidate to deep-dive:", names)
            cand = filtered[names.index(selected)]

            col_ai, col_text = st.columns([1, 2])
            
            with col_ai:
                st.subheader("🧠 AI Assessment")
                sc_class = get_score_class(cand["score"])
                st.markdown(f"<div class='{sc_class}' style='font-size: 3rem;'>{cand['score']}%</div>", unsafe_allow_html=True)
                st.caption("Semantic Alignment Score")
                
                st.markdown("#### Detected Competencies")
                for s in cand.get("matched_skills", []):
                    st.markdown(f"- ✅ {s}")
                    
                st.markdown("#### Missing Keywords")
                for s in cand.get("missing_skills", []):
                    st.markdown(f"- ❌ {s}")
                    
            with col_text:
                st.subheader("🔒 Candidate privacy")
                st.info("Original filenames and extracted resume text are not included in the results. Candidate numbers follow upload order.")

    # =====================================================
    # TAB 3: SHORTLIST
    # =====================================================
    with tab3:
        if not st.session_state.shortlist:
            st.info("Your shortlist is empty. Go to the Leaderboard to add top candidates.")
        else:
            st.subheader(f"⭐ Interview Pipeline ({len(st.session_state.shortlist)} Candidates)")
            
            # Simple display of shortlisted folks
            for i, c in enumerate(st.session_state.shortlist):
                st.markdown(f"**{i+1}. {c['name']}** — {c['score']}% (File: {c['filename']})")
                
            st.divider()
            
            # Export logic
            df = pd.DataFrame(st.session_state.shortlist)[["name", "score", "filename", "matched_skills", "missing_skills"]]
            csv = df.to_csv(index=False).encode("utf-8")

            col_export, col_clear, _ = st.columns([2, 2, 4])
            with col_export:
                st.download_button(
                    "📥 Export as CSV",
                    csv,
                    f"{selected_role}_shortlist.csv",
                    "text/csv",
                    use_container_width=True,
                    type="primary"
                )
            with col_clear:
                if st.button("🗑 Clear Shortlist", use_container_width=True):
                    st.session_state.shortlist = []
                    st.rerun()
