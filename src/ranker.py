"""Local semantic matching for the maritime resume demo."""

from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from sentence_transformers import SentenceTransformer, util

from src.config import BASE_MODEL_NAME, MODEL_PATH


class RankerEngine:
    """Compare resume text with a role description using sentence embeddings."""

    def __init__(self) -> None:
        model_source = str(MODEL_PATH) if MODEL_PATH.is_dir() else BASE_MODEL_NAME
        self.model = SentenceTransformer(model_source)

    @staticmethod
    def _extract_text(file_path: str | Path) -> str:
        try:
            pages = PyPDFLoader(str(file_path)).load()
        except Exception as exc:
            raise ValueError("Could not read an uploaded PDF.") from exc
        return " ".join(page.page_content for page in pages).strip()

    def rank_resumes(
        self,
        resume_paths: list[str | Path],
        job_description: str,
        required_keywords: list[str],
    ) -> list[dict]:
        if not job_description.strip():
            raise ValueError("The selected role has no description.")

        job_embedding = self.model.encode(
            job_description,
            convert_to_tensor=True,
            normalize_embeddings=True,
        )
        results = []

        for index, path in enumerate(resume_paths, start=1):
            resume_text = self._extract_text(path)
            if not resume_text:
                continue

            resume_embedding = self.model.encode(
                resume_text,
                convert_to_tensor=True,
                normalize_embeddings=True,
            )
            cosine_similarity = float(util.cos_sim(job_embedding, resume_embedding).item())
            # This display scale is a normalized similarity range, not a probability.
            display_score = max(0.0, min(100.0, (cosine_similarity + 1.0) * 50.0))
            lowered_text = resume_text.casefold()
            matched = [word for word in required_keywords if word.casefold() in lowered_text]
            missing = [word for word in required_keywords if word.casefold() not in lowered_text]

            results.append(
                {
                    "filename": f"Candidate {index:02d}",
                    "name": f"Candidate {index:02d}",
                    "score": round(display_score, 2),
                    "cosine_similarity": round(cosine_similarity, 4),
                    "matched_skills": matched,
                    "missing_skills": missing,
                }
            )

        return sorted(results, key=lambda item: item["score"], reverse=True)
