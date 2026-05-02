from typing import Any, Optional

from pydantic import BaseModel, Field


class CropBox(BaseModel):
    x: int
    y: int
    w: int
    h: int
    confidence: float = 0.0


class JobCreateResponse(BaseModel):
    job_id: str
    status: str


class JobDetailResponse(BaseModel):
    job_id: str
    status: str
    progress: int = Field(ge=0, le=100)
    input_path: Optional[str] = None
    output_path: Optional[str] = None
    fallback_used: bool = False
    error: Optional[str] = None
    crop_boxes: list[CropBox] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
