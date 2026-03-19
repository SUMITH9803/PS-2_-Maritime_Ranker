from fastapi import FastAPI, UploadFile, File, Form
from typing import List
import shutil
import os
import json
from src.ranker import RankerEngine
from src.config import JOBS_DB_PATH, TEMP_UPLOAD_DIR

app = FastAPI(title="Maritime ATS Backend")

# Initialize Logic Engine
ranker = RankerEngine()

# Ensure temp dir exists
if not os.path.exists(TEMP_UPLOAD_DIR):
    os.makedirs(TEMP_UPLOAD_DIR)

# Load Jobs Database
with open(JOBS_DB_PATH, "r") as f:
    JOBS_DB = json.load(f)

@app.get("/roles")
def get_roles():
    """Return available job roles."""
    return JOBS_DB

@app.post("/rank_batch")
async def rank_batch(
    files: List[UploadFile] = File(...), 
    role_name: str = Form(...)
):
    """
    Receives PDFs, saves them, runs AI ranking, cleans up.
    """
    saved_paths = []
    
    # 1. Save Uploaded Files Locally
    for file in files:
        file_path = TEMP_UPLOAD_DIR / file.filename
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        saved_paths.append(str(file_path))
    
    # 2. Get Job Details
    role_data = JOBS_DB.get(role_name, {})
    job_desc = role_data.get("description", "")
    keywords = role_data.get("keywords", [])
    
    # 3. Run AI Logic (No Feedback)
    results = ranker.rank_resumes(saved_paths, job_desc, keywords)
    
    # 4. Cleanup Temp Files
    for path in saved_paths:
        try: os.remove(path)
        except: pass
        
    return {"status": "success", "results": results}