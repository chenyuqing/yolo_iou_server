import asyncio
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Dict, Optional

from fastapi import UploadFile

from app.schemas import JobDetailResponse
from app.services.yolo_crop_service import JobState, YOLOCropService


class JobService:
    def __init__(self) -> None:
        self.jobs: Dict[str, JobState] = {}
        self.crop_service = YOLOCropService()
        self.base_dir = Path(tempfile.gettempdir()) / "yolo_iou_server"
        self.output_dir = Path.cwd() / "outputs"
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    async def create_job(self, file: UploadFile) -> str:
        job_id = str(uuid.uuid4())
        safe_name = Path(file.filename or "upload.mp4").name
        input_path = self.base_dir / f"{job_id}_{safe_name}"
        with input_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        self.jobs[job_id] = JobState(job_id=job_id, input_path=str(input_path))
        return job_id

    async def process_job(self, job_id: str) -> None:
        job = self.jobs[job_id]
        output_path = self.output_dir / f"{job_id}_cropped.mp4"
        try:
            job.status = "analyzing"
            job.progress = 10
            crop_boxes, metadata = await asyncio.to_thread(self.crop_service.analyze, job.input_path)
            job.progress = 70
            job.crop_boxes = crop_boxes
            job.metadata = metadata
            job.fallback_used = any(box.get("fallback", False) for box in crop_boxes)

            job.status = "rendering"
            job.progress = 85
            await asyncio.to_thread(self.crop_service.render, job.input_path, str(output_path), crop_boxes)
            job.output_path = str(output_path)
            job.metadata["render_backend"] = "ffmpeg"
            job.metadata["audio_mode"] = "aac"
            job.metadata["audio_preserved"] = True
            job.progress = 100
            job.status = "completed"
            # 上传源文件只在分析和渲染时需要，完成后立即清理，避免临时目录堆积。
            self._remove_path(job.input_path)
        except Exception as exc:
            job.status = "failed"
            job.error = str(exc)
            job.fallback_used = True
            # 失败时同时清理上传源文件和可能残留的输出文件，避免半成品滞留。
            self._remove_path(job.input_path)
            self._remove_path(str(output_path))

    def cleanup_job_files(self, job_id: str, remove_output: bool = False) -> None:
        # 对外提供显式清理入口，方便在结果使用完毕后再释放输出文件。
        job = self.jobs[job_id]
        self._remove_path(job.input_path)
        if remove_output:
            self._remove_path(job.output_path)

    def get_job(self, job_id: str) -> JobDetailResponse:
        job = self.jobs[job_id]
        return JobDetailResponse(
            job_id=job.job_id,
            status=job.status,
            progress=job.progress,
            input_path=job.input_path,
            output_path=job.output_path,
            fallback_used=job.fallback_used,
            error=job.error,
            crop_boxes=job.crop_boxes,
            metadata=job.metadata,
        )

    def get_result_payload(self, job_id: str) -> dict:
        job = self.jobs[job_id]
        return {
            "job_id": job.job_id,
            "status": job.status,
            "input_path": job.input_path,
            "output_path": job.output_path,
            "fallback_used": job.fallback_used,
            "error": job.error,
            "crop_boxes": job.crop_boxes,
            "metadata": job.metadata,
        }

    def _remove_path(self, path: Optional[str]) -> None:
        # 统一处理临时文件删除，缺失文件直接忽略，避免清理逻辑影响主流程。
        if not path:
            return

        Path(path).unlink(missing_ok=True)
