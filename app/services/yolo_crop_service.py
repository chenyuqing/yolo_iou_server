import os
import json
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from app.services.iou_tracker import Detection, SimpleIoUTracker


@dataclass
class JobState:
    job_id: str
    status: str = "queued"
    progress: int = 0
    input_path: Optional[str] = None
    output_path: Optional[str] = None
    fallback_used: bool = False
    error: Optional[str] = None
    crop_boxes: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


class YOLOCropService:
    def __init__(
        self,
        model_path: Optional[str] = None,
        detection_interval: int = 10,
        confidence_threshold: float = 0.5,
        target_width: int = 720,
        target_height: int = 1280,
    ) -> None:
        self.model_path = model_path
        self.detection_interval = detection_interval
        self.confidence_threshold = confidence_threshold
        self.target_width = target_width
        self.target_height = target_height
        self._model = None

    def load_model(self):
        if self._model is not None:
            return self._model

        model_path = self.model_path or os.getenv("YOLO_MODEL_PATH")
        if not model_path:
            local_model = Path.cwd() / "models" / "yolov8n.pt"
            if local_model.exists():
                model_path = str(local_model)

        try:
            from ultralytics import YOLO
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "ultralytics is required for YOLO analysis. Install project dependencies first."
            ) from exc

        if model_path:
            self._model = YOLO(model_path)
            return self._model

        raise RuntimeError(
            "No YOLO model found. Set YOLO_MODEL_PATH or place models/yolov8n.pt in the project root."
        )

    def _probe_video(self, video_path: str) -> dict[str, Any]:
        probe_cmd = [
            "ffprobe",
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            video_path,
        ]
        result = subprocess.run(probe_cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(result.stderr.strip() or f"Unable to probe video: {video_path}")

        payload = json.loads(result.stdout)
        video_stream = next((stream for stream in payload.get("streams", []) if stream.get("codec_type") == "video"), None)
        if not video_stream:
            raise RuntimeError("No video stream found")

        frame_rate = video_stream.get("r_frame_rate", "30/1")
        if "/" in frame_rate:
            numerator, denominator = frame_rate.split("/", 1)
            fps = float(numerator) / float(denominator) if float(denominator) else 30.0
        else:
            fps = float(frame_rate)

        format_info = payload.get("format", {})
        return {
            "width": int(video_stream.get("width", 0)),
            "height": int(video_stream.get("height", 0)),
            "fps": fps or 30.0,
            "frame_count": int(float(video_stream.get("nb_frames", format_info.get("nb_frames", 0) or 0) or 0)),
            "duration": float(format_info.get("duration", 0) or 0),
        }

    def analyze(self, video_path: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        video_info = self._probe_video(video_path)
        fps = video_info["fps"]
        frame_count = video_info["frame_count"]
        width = video_info["width"]
        height = video_info["height"]

        model = self.load_model()
        tracker = SimpleIoUTracker()
        crop_boxes: list[dict[str, Any]] = []
        frame_size = width * height * 3
        sample_step = max(1, self.detection_interval)

        decode_cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            video_path,
            "-vf",
            f"select=not(mod(n\\,{sample_step}))",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]
        process = subprocess.Popen(decode_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

        sampled_index = 0
        try:
            while True:
                raw_frame = process.stdout.read(frame_size) if process.stdout else b""
                if len(raw_frame) < frame_size:
                    break

                frame = np.frombuffer(raw_frame, dtype=np.uint8).reshape((height, width, 3))
                frame_bgr = frame[:, :, ::-1]

                detections: list[Detection] = []
                results = model.predict(frame_bgr, verbose=False, classes=[0], conf=self.confidence_threshold)
                for result in results:
                    boxes = getattr(result, "boxes", None)
                    if boxes is None:
                        continue
                    for box in boxes:
                        xyxy = box.xyxy[0].tolist()
                        x1, y1, x2, y2 = [int(v) for v in xyxy]
                        detections.append(
                            Detection(
                                x=max(0, x1),
                                y=max(0, y1),
                                w=max(1, x2 - x1),
                                h=max(1, y2 - y1),
                                confidence=float(box.conf[0].item()) if getattr(box, "conf", None) is not None else 0.0,
                            )
                        )

                current = tracker.update(detections)
                frame_index = sampled_index * sample_step
                if current is None:
                    current = self._center_fallback(width, height)
                    fallback = True
                else:
                    fallback = False

                crop_box = self._build_crop_box(current, width, height)
                crop_boxes.append(
                    {
                        "frame_index": frame_index,
                        "x": crop_box.x,
                        "y": crop_box.y,
                        "w": crop_box.w,
                        "h": crop_box.h,
                        "confidence": crop_box.confidence,
                        "fallback": fallback,
                    }
                )
                sampled_index += 1

            stderr = process.stderr.read().decode("utf-8", errors="ignore") if process.stderr else ""
            return_code = process.wait()
            if return_code != 0:
                raise RuntimeError(stderr.strip() or "ffmpeg frame decode failed")
        finally:
            if process.stdout:
                process.stdout.close()
            if process.stderr:
                process.stderr.close()

        metadata = {
            "fps": fps,
            "frame_count": frame_count,
            "source_width": width,
            "source_height": height,
            "sample_step": sample_step,
            "sampled_frames": len(crop_boxes),
            "analysis_backend": "ffmpeg",
            "detection_model": "yolo",
        }
        return crop_boxes, metadata

    def render(self, input_path: str, output_path: str, crop_boxes: list[dict[str, Any]]) -> None:
        if not crop_boxes:
            raise RuntimeError("No crop boxes available for rendering")

        video_info = self._probe_video(input_path)
        fps = video_info["fps"]
        source_w = video_info["width"]
        source_h = video_info["height"]

        crop_w, crop_h = self._compute_crop_dimensions(source_w, source_h)
        x_expr, y_expr = self._build_dynamic_crop_expressions(crop_boxes, fps, crop_w, crop_h)

        output_path_obj = Path(output_path)
        output_path_obj.parent.mkdir(parents=True, exist_ok=True)

        filter_script_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile("w", suffix=".ffgraph", delete=False) as filter_file:
                filter_script_path = Path(filter_file.name)
                filter_file.write(
                    f"[0:v]crop=w={crop_w}:h={crop_h}:x='{x_expr}':y='{y_expr}',"
                    f"scale={self.target_width}:{self.target_height},format=yuv420p[vout]\n"
                )

            cmd = [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                input_path,
                "-filter_complex_script",
                str(filter_script_path),
                "-map",
                "[vout]",
                "-map",
                "0:a?",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                output_path,
            ]
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0:
                raise RuntimeError(result.stderr.strip() or "ffmpeg render failed")
        finally:
            if filter_script_path and filter_script_path.exists():
                filter_script_path.unlink(missing_ok=True)

    def _build_crop_box(self, detection: Detection, source_w: int, source_h: int):
        target_ratio = self.target_width / self.target_height
        crop_h = source_h
        crop_w = int(crop_h * target_ratio)
        if crop_w > source_w:
            crop_w = source_w
            crop_h = int(crop_w / target_ratio)

        center_x = detection.x + detection.w // 2
        center_y = detection.y + detection.h // 2
        x = max(0, min(source_w - crop_w, center_x - crop_w // 2))
        y = max(0, min(source_h - crop_h, center_y - crop_h // 2))
        return Detection(x=x, y=y, w=crop_w, h=crop_h, confidence=detection.confidence)

    def _compute_crop_dimensions(self, source_w: int, source_h: int) -> tuple[int, int]:
        target_ratio = self.target_width / self.target_height
        crop_h = source_h
        crop_w = int(crop_h * target_ratio)
        if crop_w > source_w:
            crop_w = source_w
            crop_h = int(crop_w / target_ratio)

        crop_w = max(2, crop_w - crop_w % 2)
        crop_h = max(2, crop_h - crop_h % 2)
        return crop_w, crop_h

    def _build_dynamic_crop_expressions(
        self,
        crop_boxes: list[dict[str, Any]],
        fps: float,
        crop_w: int,
        crop_h: int,
    ) -> tuple[str, str]:
        sample_stride = max(1, int(round(fps / 2)))
        times: list[float] = []
        xs: list[int] = []
        ys: list[int] = []

        for index, box in enumerate(crop_boxes):
            if index % sample_stride != 0 and index != len(crop_boxes) - 1:
                continue
            times.append(index / fps if fps else 0.0)
            xs.append(max(0, int(box["x"])))
            ys.append(max(0, int(box["y"])))

        if not times:
            times = [0.0]
            xs = [0]
            ys = [0]

        # FFmpeg 的嵌套 if 表达式长度有限，真实长视频如果控制点过多会直接解析失败。
        # 这里再做一次上限收敛，保留首尾和均匀采样点，避免表达式爆炸。
        max_points = 24
        if len(times) > max_points:
            selected_indexes = self._select_evenly_spaced_indexes(len(times), max_points)
            times = [times[index] for index in selected_indexes]
            xs = [xs[index] for index in selected_indexes]
            ys = [ys[index] for index in selected_indexes]

        x_expr = self._build_piecewise_expression(times, xs)
        y_expr = self._build_piecewise_expression(times, ys)
        x_expr = f"min(max({x_expr},0),iw-{crop_w})"
        y_expr = f"min(max({y_expr},0),ih-{crop_h})"
        return x_expr, y_expr

    def _build_piecewise_expression(self, times: list[float], values: list[int]) -> str:
        expr = str(values[-1])
        for t, value in reversed(list(zip(times[:-1], values[:-1]))):
            expr = f"if(lt(t,{t:.3f}),{value},{expr})"
        return expr

    def _select_evenly_spaced_indexes(self, total: int, limit: int) -> list[int]:
        # 均匀采样索引，确保首尾都保留，避免长视频拼出过深的嵌套表达式。
        if limit >= total:
            return list(range(total))
        if limit <= 1:
            return [0]

        step = (total - 1) / float(limit - 1)
        indexes: list[int] = []
        last_index = -1
        for position in range(limit):
            index = int(round(position * step))
            if index <= last_index:
                index = last_index + 1
            if position == limit - 1:
                index = total - 1
            indexes.append(min(index, total - 1))
            last_index = indexes[-1]
        return indexes

    def _center_fallback(self, source_w: int, source_h: int) -> Detection:
        target_ratio = self.target_width / self.target_height
        crop_h = source_h
        crop_w = int(crop_h * target_ratio)
        if crop_w > source_w:
            crop_w = source_w
            crop_h = int(crop_w / target_ratio)
        x = max(0, (source_w - crop_w) // 2)
        y = max(0, (source_h - crop_h) // 2)
        return Detection(x=x, y=y, w=crop_w, h=crop_h, confidence=0.0)
