from pydantic import BaseModel, Field, validator
from typing import List, Optional, Dict, Any
from datetime import datetime
import re

class VideoUploadResponse(BaseModel):
    video_id: str
    status: str
    message: str
    created_at: Optional[str] = None

class ProcessingStatus(BaseModel):
    video_id: str
    status: str  # uploaded, processing, completed, error
    progress: int = Field(ge=0, le=100)
    golden_moments: Optional[List[Dict[str, Any]]] = None
    error: Optional[str] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    processing_started_at: Optional[str] = None
    processing_completed_at: Optional[str] = None
    processing_duration_seconds: Optional[float] = None
    warning: Optional[str] = None
    file_status: Optional[Dict[str, Any]] = None
    job_status: Optional[str] = None
    job_attempts: Optional[int] = None
    job_error: Optional[str] = None
    job_claimed_by: Optional[str] = None
    job_claimed_at: Optional[str] = None

class GoldenMoment(BaseModel):
    id: str
    start_time: float
    end_time: float
    duration: float
    score: float = Field(ge=0, le=100)
    title: str
    description: str
    keywords: List[str]
    output_path: Optional[str] = None
    original_filename: Optional[str] = None

class VideoMetadata(BaseModel):
    duration: float
    width: int
    height: int
    fps: float
    bitrate: int
    format: str
    size_bytes: int

class TimeRangeConfig(BaseModel):
    """时间区间配置"""
    enabled: bool = False
    start_time: str = "00:00:00"  # 格式: HH:MM:SS
    end_time: str = "00:00:00"    # 格式: HH:MM:SS
    start_time_in_seconds: Optional[int] = None
    end_time_in_seconds: Optional[int] = None

    @validator('start_time', 'end_time')
    def validate_time_format(cls, v):
        if v and v != "00:00:00":
            # 验证时间格式 HH:MM:SS
            time_pattern = r'^([0-1]?[0-9]|2[0-3]):([0-5][0-9]):([0-5][0-9])$'
            if not re.match(time_pattern, v):
                raise ValueError('时间格式必须为 HH:MM:SS')
        return v

    @validator('end_time')
    def validate_time_range(cls, v, values):
        if v and v != "00:00:00" and 'start_time' in values:
            start_time = values['start_time']
            if start_time and start_time != "00:00:00":
                # 转换为秒数进行比较
                def time_to_seconds(time_str):
                    parts = time_str.split(':')
                    return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])

                start_seconds = time_to_seconds(start_time)
                end_seconds = time_to_seconds(v)

                if end_seconds <= start_seconds:
                    raise ValueError('结束时间必须晚于开始时间')
        return v

class UploadRequest(BaseModel):
    youtube_url: Optional[str] = None
    title: Optional[str] = None
    description: Optional[str] = None

class ProcessingRequest(BaseModel):
    video_id: str
    platform: str = "tiktok"
    max_duration: int = 60
    include_subtitles: bool = True

class PublishRequest(BaseModel):
    video_id: str
    clip_id: str
    title: str
    description: str
    hashtags: List[str]

# 批量处理相关模型
class BatchUploadResponse(BaseModel):
    batch_id: str
    status: str
    message: str
    files_count: int
    created_at: str

class BatchFileStatus(BaseModel):
    video_id: str
    filename: str
    status: str  # pending, processing, completed, failed
    progress: int = Field(ge=0, le=100)
    error: Optional[str] = None
    golden_moments_count: Optional[int] = None
    download_url: Optional[str] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None

class BatchStatus(BaseModel):
    batch_id: str
    status: str  # processing, completed, partial, failed
    total_files: int
    completed_files: int
    failed_files: int
    progress: int = Field(ge=0, le=100)
    files: List[BatchFileStatus]
    created_at: str
    updated_at: str

class PresetTemplate(BaseModel):
    id: str
    name: str
    description: str
    platform_config: Dict[str, Any]
    ai_model_config: Dict[str, Any]  # 改名避免与Pydantic的model_config冲突
    human_tracking_config: Dict[str, Any]
    custom_prompt: Optional[str] = None
    tags: List[str]
    is_default: bool = False
    usage_count: int = 0
    created_at: str
