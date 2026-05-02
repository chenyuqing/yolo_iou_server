import unittest

from app.services.iou_tracker import Detection, SimpleIoUTracker, bbox_iou


class TestIoUTracker(unittest.TestCase):
    """覆盖 IoU 计算和简单跟踪器的核心行为。"""

    def test_bbox_iou_overlap(self) -> None:
        # 验证两个检测框有重叠时，IoU 落在 0 和 1 之间。
        a = Detection(x=0, y=0, w=10, h=10)
        b = Detection(x=5, y=5, w=10, h=10)
        self.assertGreater(bbox_iou(a, b), 0)
        self.assertLess(bbox_iou(a, b), 1)

    def test_tracker_prefers_best_iou(self) -> None:
        # 验证跟踪器优先选择与上一帧 IoU 更高的目标。
        tracker = SimpleIoUTracker()
        tracker.last_detection = Detection(x=0, y=0, w=10, h=10)

        result = tracker.update(
            [
                Detection(x=1, y=1, w=10, h=10, confidence=0.5),
                Detection(x=50, y=50, w=10, h=10, confidence=0.9),
            ]
        )

        self.assertIsNotNone(result)
        self.assertEqual(result.x, 1)


if __name__ == "__main__":
    unittest.main()
