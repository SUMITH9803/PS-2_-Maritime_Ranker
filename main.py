"""Local FastAPI endpoint for the maritime resume-matching demo."""

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from src.config import JOB_DESCRIPTIONS
from src.ranker import RankerEngine

MAX_FILES = 10
MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_BATCH_BYTES = 50 * 1024 * 1024

app = FastAPI(
    title="Maritime Resume Matcher",
    description="A local prototype for semantic comparison of resumes and role descriptions.",
    version="1.0.0",
)
ranker = RankerEngine()


@app.get("/roles")
def get_roles() -> dict:
    """Return the demonstration roles available to the matcher."""
    return JOB_DESCRIPTIONS


@app.post("/rank_batch")
async def rank_batch(
    files: Annotated[list[UploadFile], File(description="PDF resumes; up to 10 files")],
    role_name: Annotated[str, Form()],
) -> dict:
    """Score a small batch of PDF files and delete temporary uploads afterward."""
    role = JOB_DESCRIPTIONS.get(role_name)
    if role is None:
        raise HTTPException(status_code=404, detail="Unknown role.")
    if not files or len(files) > MAX_FILES:
        raise HTTPException(status_code=400, detail=f"Upload between 1 and {MAX_FILES} PDF files.")

    saved_paths: list[Path] = []
    total_bytes = 0
    try:
        with TemporaryDirectory(prefix="maritime-ranker-") as temp_dir:
            for index, upload in enumerate(files, start=1):
                if Path(upload.filename or "").suffix.casefold() != ".pdf":
                    raise HTTPException(status_code=415, detail="Only PDF files are supported.")

                content = await upload.read(MAX_FILE_BYTES + 1)
                if len(content) > MAX_FILE_BYTES:
                    raise HTTPException(status_code=413, detail="Each PDF must be 10 MiB or smaller.")
                total_bytes += len(content)
                if total_bytes > MAX_BATCH_BYTES:
                    raise HTTPException(status_code=413, detail="The upload batch exceeds 50 MiB.")
                if not content.startswith(b"%PDF-"):
                    raise HTTPException(status_code=415, detail="An uploaded file is not a valid PDF.")

                path = Path(temp_dir) / f"candidate-{index:02d}.pdf"
                path.write_bytes(content)
                saved_paths.append(path)

            job_description = role["description"]
            try:
                results = ranker.rank_resumes(saved_paths, job_description, role["keywords"])
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc

            return {
                "status": "success",
                "score_note": "Similarity is a ranking aid, not a probability or hiring recommendation.",
                "results": results,
            }
    finally:
        for upload in files:
            await upload.close()
