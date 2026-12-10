"""Paths and settings for the local resume-matching prototype."""

import json
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
JOBS_DB_PATH = DATA_DIR / "jobs_db.json"
MODEL_PATH = Path(os.getenv("RANKER_MODEL_PATH", BASE_DIR / "models/maritime_model_v2"))
BASE_MODEL_NAME = os.getenv("RANKER_BASE_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

with JOBS_DB_PATH.open(encoding="utf-8") as jobs_file:
    JOB_DESCRIPTIONS = json.load(jobs_file)
