from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass
class Detection:
    x: int
    y: int
    w: int
    h: int
    confidence: float = 0.0


def bbox_iou(a: Detection, b: Detection) -> float:
    ax1, ay1, ax2, ay2 = a.x, a.y, a.x + a.w, a.y + a.h
    bx1, by1, bx2, by2 = b.x, b.y, b.x + b.w, b.y + b.h

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0

    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    area_a = a.w * a.h
    area_b = b.w * b.h
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0 else 0.0


class SimpleIoUTracker:
    def __init__(self, iou_threshold: float = 0.3, max_lost_frames: int = 5) -> None:
        self.iou_threshold = iou_threshold
        self.max_lost_frames = max_lost_frames
        self.last_detection: Optional[Detection] = None
        self.lost_frames = 0

    def update(self, detections: List[Detection]) -> Optional[Detection]:
        if not detections:
            self.lost_frames += 1
            if self.lost_frames > self.max_lost_frames:
                self.last_detection = None
            return self.last_detection

        if self.last_detection is None:
            self.last_detection = max(detections, key=lambda d: d.confidence)
            self.lost_frames = 0
            return self.last_detection

        best_detection = None
        best_iou = 0.0
        for detection in detections:
            current_iou = bbox_iou(self.last_detection, detection)
            if current_iou > best_iou:
                best_iou = current_iou
                best_detection = detection

        if best_detection and best_iou >= self.iou_threshold:
            self.last_detection = best_detection
            self.lost_frames = 0
            return best_detection

        self.lost_frames += 1
        if self.lost_frames > self.max_lost_frames:
            self.last_detection = max(detections, key=lambda d: d.confidence)
            self.lost_frames = 0
        return self.last_detection

