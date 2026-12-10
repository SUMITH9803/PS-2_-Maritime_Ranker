"""Optional model fine-tuning using local, rights-cleared PDF examples."""

import math
import random
import re
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from sentence_transformers import InputExample, SentenceTransformer, losses
from torch.utils.data import DataLoader

from src.config import BASE_DIR, BASE_MODEL_NAME, JOB_DESCRIPTIONS

RESUME_DIR = BASE_DIR / "data" / "synthetic_resumes"
OUTPUT_DIR = BASE_DIR / "models" / "maritime_model_v2"
BATCH_SIZE = 16
EPOCHS = 4


def extract_text(pdf_path: Path) -> str:
    try:
        pages = PyPDFLoader(str(pdf_path)).load()
    except Exception as exc:
        print(f"Skipping unreadable PDF: {pdf_path.name} ({exc})")
        return ""
    return " ".join(page.page_content for page in pages).strip()


def detect_role(text: str) -> str | None:
    normalized = text.casefold()
    best_role = None
    best_count = 1
    for role_name, role_data in JOB_DESCRIPTIONS.items():
        matches = 0
        for keyword in role_data["keywords"]:
            pattern = rf"\b{re.escape(keyword.casefold())}\b"
            matches += bool(re.search(pattern, normalized))
        if matches > best_count:
            best_role, best_count = role_name, matches
    return best_role


def load_examples() -> list[InputExample]:
    if not RESUME_DIR.is_dir():
        raise FileNotFoundError(
            f"Create {RESUME_DIR.relative_to(BASE_DIR)} and add rights-cleared synthetic PDFs."
        )

    examples = []
    for pdf_path in sorted(RESUME_DIR.glob("*.pdf")):
        resume_text = extract_text(pdf_path)
        role_name = detect_role(resume_text) if resume_text else None
        if role_name:
            examples.append(
                InputExample(
                    texts=[JOB_DESCRIPTIONS[role_name]["description"], resume_text]
                )
            )

    return examples


def train_model() -> None:
    examples = load_examples()
    if len(examples) < 2:
        raise ValueError("At least two role-matched synthetic PDFs are needed for training.")

    random.seed(42)
    random.shuffle(examples)
    model = SentenceTransformer(BASE_MODEL_NAME)
    model.max_seq_length = 256
    loader = DataLoader(examples, shuffle=True, batch_size=min(BATCH_SIZE, len(examples)))
    loss = losses.MultipleNegativesRankingLoss(model)
    total_steps = math.ceil(len(examples) / min(BATCH_SIZE, len(examples))) * EPOCHS

    model.fit(
        train_objectives=[(loader, loss)],
        epochs=EPOCHS,
        warmup_steps=max(1, int(total_steps * 0.1)),
        show_progress_bar=True,
        output_path=str(OUTPUT_DIR),
    )
    print(f"Saved the local model to {OUTPUT_DIR.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    train_model()
