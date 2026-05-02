from fastapi import APIRouter, BackgroundTasks, File, HTTPException, UploadFile

from app.schemas import JobCreateResponse, JobDetailResponse
from app.services.job_service import JobService

router = APIRouter()
job_service = JobService()


@router.get("/health")
def health() -> dict:
    return {"status": "ok"}


@router.post("/v1/jobs", response_model=JobCreateResponse)
async def create_job(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
) -> JobCreateResponse:
    job_id = await job_service.create_job(file)
    background_tasks.add_task(job_service.process_job, job_id)
    return JobCreateResponse(job_id=job_id, status="queued")


@router.get("/v1/jobs/{job_id}", response_model=JobDetailResponse)
def get_job(job_id: str) -> JobDetailResponse:
    try:
        return job_service.get_job(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="job not found") from exc


@router.get("/v1/jobs/{job_id}/result")
def get_result(job_id: str) -> dict:
    try:
        return job_service.get_result_payload(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="job not found") from exc
