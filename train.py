import os
import json
import random
import math
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader
from langchain_community.document_loaders import PyPDFLoader

# ================= CONFIGURATION =================
BASE_MODEL_NAME = "all-MiniLM-L6-v2"

# --- FIXED PATHS ---
OUTPUT_PATH = "models/maritime_model_v2"
RESUME_FOLDER = "data/synthetic_resumes"
JOBS_DB_PATH = "data/jobs_db.json"

# Training Hyperparameters
BATCH_SIZE = 16
NUM_EPOCHS = 4  
# =================================================

def load_jobs_db():
    """Loads the detailed Job Description JSON."""
    if not os.path.exists(JOBS_DB_PATH):
        print(f"📂 Current Working Directory: {os.getcwd()}")
        raise FileNotFoundError(f"❌ Error: {JOBS_DB_PATH} not found. Check your paths.")
    
    with open(JOBS_DB_PATH, "r", encoding="utf-8") as f:
        print("✅ Loaded structured Job Descriptions.")
        return json.load(f)

def build_full_job_text(role_data):
    """
    Constructs a rich Semantic Anchor from the newly expanded JSON fields.
    """
    fields = [
        role_data.get("department", ""),
        role_data.get("vessel_type", ""),
        role_data.get("job_summary", ""),
        role_data.get("operational_authority", ""),
        role_data.get("key_responsibilities", ""),
        role_data.get("compliance", ""),
        role_data.get("mandatory_qualifications", ""),
        role_data.get("preferred_qualifications", ""),
        role_data.get("competencies", "")
    ]
    # Join all available fields into one massive semantic text block
    return " ".join([str(f) for f in fields if f]).strip()

def extract_text_from_pdf(filepath):
    """Safely extracts text from a PDF file."""
    try:
        loader = PyPDFLoader(filepath)
        pages = loader.load()
        text = " ".join([p.page_content for p in pages])
        return text.replace("\n", " ").strip()
    except Exception as e:
        print(f"❌ Error reading {filepath}: {e}")
        return ""

def detect_role_from_resume(content, jobs_db):
    """
    Labels the training data by finding which role keyword appears in the resume.
    Includes smart boundary checking to prevent 'AB' from triggering on 'Cabin'.
    """
    content_lower = content.lower()
    header = content_lower[:3000] # Look at the first 3000 chars

    best_match = None
    best_score = 0

    for role_name, role_data in jobs_db.items():
        keywords = role_data.get("keywords", [])
        match_count = 0

        for keyword in keywords:
            kw = keyword.lower().strip()
            
            # For short acronyms (like AB, ETO, OS), require strict word boundaries
            if len(kw) <= 3:
                patterns = [
                    f" {kw} ", f" {kw},", f" {kw}.", 
                    f" {kw}\n", f"\n{kw} ", f"({kw})", 
                    f" {kw}:", f":{kw} "
                ]
                if any(p in header for p in patterns):
                    match_count += 1
            else:
                if kw in header:
                    match_count += 1

        # Require at least 2 matching keywords to confidently label the resume
        if match_count > best_score and match_count >= 2:
            best_score = match_count
            best_match = role_name

    return best_match

def load_training_data(jobs_db):
    train_examples = []
    
    if not os.path.exists(RESUME_FOLDER):
        raise FileNotFoundError(f"❌ Error: {RESUME_FOLDER} not found.")

    files = [f for f in os.listdir(RESUME_FOLDER) if f.endswith(".pdf")]
    print(f"📂 Found {len(files)} resumes. Processing...")

    success_count = 0
    role_counts = {}

    for filename in files:
        filepath = os.path.join(RESUME_FOLDER, filename)
        resume_text = extract_text_from_pdf(filepath)

        if not resume_text:
            continue

        matched_role = detect_role_from_resume(resume_text, jobs_db)

        if matched_role:
            # 1. Build the Anchor (The highly detailed Job Spec)
            positive_job_text = build_full_job_text(jobs_db[matched_role])

            # 2. Create the Pair (Anchor, Positive)
            train_examples.append(
                InputExample(texts=[positive_job_text, resume_text])
            )
            success_count += 1
            role_counts[matched_role] = role_counts.get(matched_role, 0) + 1

    print(f"\n✅ Generated {success_count} clean training pairs.")
    print("📊 Training Data Distribution:")
    for role, count in sorted(role_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"   {role}: {count} resumes")
        
    return train_examples

def train_model():
    # 1. Load Base Model
    print("⚡ Loading base model...")
    model = SentenceTransformer(BASE_MODEL_NAME)
    
    # --- CRITICAL FIX: Token Limit ---
    # Forces the model to read up to 512 tokens to handle your expanded JSON
    model.max_seq_length = 512 

    # 2. Prepare Data
    jobs_db = load_jobs_db()
    train_examples = load_training_data(jobs_db)

    if not train_examples:
        print("❌ CRITICAL: No training data created. Check resume keywords vs JSON.")
        return

    # Shuffle for contrastive learning
    random.shuffle(train_examples)

    train_dataloader = DataLoader(
        train_examples,
        shuffle=True,
        batch_size=BATCH_SIZE
    )

    # 3. Define Loss Function (Multiple Negatives Ranking Loss)
    train_loss = losses.MultipleNegativesRankingLoss(model)

    # --- CRITICAL FIX: Dynamic Warmup ---
    total_steps = math.ceil(len(train_examples) / BATCH_SIZE) * NUM_EPOCHS
    dynamic_warmup = int(total_steps * 0.10) # 10% of total steps

    # 4. Run Training
    print(f"\n🚀 Starting training for {NUM_EPOCHS} epochs...")
    print(f"   Total steps: {total_steps} | Warmup steps: {dynamic_warmup}")
    
    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=NUM_EPOCHS,
        warmup_steps=dynamic_warmup,
        show_progress_bar=True,
        output_path=OUTPUT_PATH
    )

    print(f"\n🎉 Training Complete! Model saved at: {OUTPUT_PATH}")

if __name__ == "__main__":
    train_model()