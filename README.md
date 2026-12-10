# Maritime Resume Matcher

A local prototype for comparing maritime role descriptions with resume text. It includes a Streamlit interface, a small FastAPI endpoint, and an optional Sentence Transformers fine-tuning script.

The project is for experimentation and portfolio demonstration. Its similarity scores are not calibrated probabilities, hiring recommendations, or a substitute for human review.

## Features

- Three editable sample roles stored in `data/jobs_db.json`.
- PDF text extraction and semantic comparison with a public Sentence Transformers model.
- Optional loading of a local fine-tuned model through `RANKER_MODEL_PATH`.
- Streamlit interface and FastAPI batch endpoint, with temporary uploads, PDF checks, and size limits.
- Candidate identifiers in results; uploaded filenames and extracted resume text are not returned.

## Run locally

Requirements: Python 3.10 or newer. The first run downloads `sentence-transformers/all-MiniLM-L6-v2` from Hugging Face unless a local model path is configured.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run ui.py
```

The web interface opens on the local machine. For the API, start a second terminal in the project directory:

```bash
uvicorn main:app --host 127.0.0.1 --port 8000
```

The API documentation is available at `http://127.0.0.1:8000/docs`. The endpoint has no authentication and is intended for local use only. Do not bind it to a public interface or expose it to the internet.

## Optional fine-tuning

Place rights-cleared synthetic PDF examples in `data/synthetic_resumes/`, with enough examples for the role keywords to identify at least two role-matched documents. Then run:

```bash
python train.py
```

The resulting model is written under `models/`, which is ignored by Git. Do not use applicant CVs or other personal data for this exercise.

## Privacy and limitations

- Real candidate resumes, training PDFs, model weights, and credentials are not included.
- Uploads are written to temporary files and removed after each batch. Keep use local and avoid uploading resumes without a valid legal basis and candidate consent.
- Similarity values are normalized for display; they are not confidence values and have not been validated for employment decisions.
- This prototype has no authentication, audit trail, fairness evaluation, or production deployment controls.
- No license is included. Confirm ownership and permissions before redistributing or reusing this internship and academic project code.
