Here's your README in clean plain-text format, ready to paste into Notepad:

```
========================================================
  ⚓ MARITIME AI RESUME RANKER
  Practice School II — Mid-Term Deliverable
  Author:       Tirumala Sumith
  Organization: AI Shipshape Ltd.
========================================================


--------------------------------------------------------
  📌 PROJECT OVERVIEW
--------------------------------------------------------

This project is a "Pure Neural Search" engine built specifically
for the maritime recruitment sector. It replaces ,
keyword-rigid Applicant Tracking Systems (ATS) with a fine-tuned
Bi-Encoder AI model. It mathematically scores seafarer resumes
(PDFs) against complex maritime job descriptions based on semantic
meaning, sea-time context, and STCW regulatory compliance.


--------------------------------------------------------
  📁 PROJECT STRUCTURE
--------------------------------------------------------

  models/maritime_model_v2/   Fine-tuned custom AI model (Contrastive Learning)
  src/ranker.py               Core logic for semantic vectorization & Cosine Similarity scoring
  src/config.py               System configuration and path management
  data/jobs_db.json           Custom Ground Truth taxonomy of 16 maritime roles
  ui.py                       The Streamlit recruiter dashboard
  main.py                     The FastAPI headless backend
  train.py                    MLOps training script used to generate the V2 model


--------------------------------------------------------
  ⚙️ INSTALLATION & SETUP
--------------------------------------------------------

  1. Extract the ZIP file to your local machine.

  2. Open your terminal and navigate into the extracted folder.

  3. Create a virtual environment (Recommended):

       python -m venv .venv

  4. Activate the virtual environment:

       Windows:    .\.venv\Scripts\activate
       Mac/Linux:  source .venv/bin/activate

  5. Install all required dependencies:

       pip install -r requirements.txt


--------------------------------------------------------
  🚀 HOW TO RUN THE APPLICATION
--------------------------------------------------------

  You have two options: the visual dashboard or the headless API.


  OPTION 1 — Recruiter Dashboard (Primary UI)
  --------------------------------------------
  Run this command:

    streamlit run ui.py

  - Opens automatically in your browser at: http://localhost:8501
  - Loads the fine-tuned maritime_model_v2 from models/ automatically.


  OPTION 2 — Headless API (Backend)
  -----------------------------------
  Run this command:

    uvicorn main:app --reload

  - Server starts at:        http://127.0.0.1:8000
  - Swagger API docs at:     http://127.0.0.1:8000/docs


========================================================
  END OF README
========================================================
```

