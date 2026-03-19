from sentence_transformers import SentenceTransformer, util

# Load your suspect model
model = SentenceTransformer("maritime_model_v2")

# Define distinct texts
job_captain = "Master Mariner Captain command vessel navigation safety"
job_cook = "Chief Cook galley food preparation hygiene catering"
resume_captain = "I am a Master Mariner with 10 years experience in command of vessels."

# Encode
emb_job_cap = model.encode(job_captain)
emb_job_cook = model.encode(job_cook)
emb_resume = model.encode(resume_captain)

# Score
score_correct = util.dot_score(emb_job_cap, emb_resume).item()
score_wrong = util.dot_score(emb_job_cook, emb_resume).item()

print(f"Captain Job vs Captain Resume: {score_correct:.4f}")
print(f"Cook Job    vs Captain Resume: {score_wrong:.4f}")

if score_wrong > 0.6:
    print("❌ CONCLUSION: Model is collapsed. It thinks everything matches.")
else:
    print("✅ CONCLUSION: Model is distinguishing correctly.")