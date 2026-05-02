import io
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from app.services.yolo_crop_service import YOLOCropService


class FakeScalar:
    """模拟 Ultralytics 张量标量的 `item()` 接口。"""

    def __init__(self, value: float) -> None:
        self._value = value

    def item(self) -> float:
        return self._value


class FakeArray:
    """模拟 Ultralytics 框坐标的 `tolist()` 接口。"""

    def __init__(self, values):
        self._values = values

    def tolist(self):
        return list(self._values)


class FakeModel:
    """返回固定检测结果的轻量模型，用来走完整的分析路径。"""

    def __init__(self, result) -> None:
        self.result = result
        self.calls = []

    def predict(self, frame_bgr, verbose=False, classes=None, conf=None):
        self.calls.append(
            {
                "shape": getattr(frame_bgr, "shape", None),
                "verbose": verbose,
                "classes": classes,
                "conf": conf,
            }
        )
        return [self.result]


class FakeProcess:
    """模拟 `ffmpeg` 解码进程，只输出一帧原始 RGB 数据。"""

    def __init__(self, frame_bytes: bytes) -> None:
        self.stdout = io.BytesIO(frame_bytes)
        self.stderr = io.BytesIO(b"")
        self._returncode = 0

    def wait(self) -> int:
        return self._returncode


class TestYOLOCropServiceIntegration(unittest.TestCase):
    """覆盖 YOLOCropService 的成功路径，尽量贴近真实接口调用。"""

    def test_analyze_generates_crop_boxes_and_metadata(self) -> None:
        # 只替换外部边界点，保留 analyze 内部的帧循环、跟踪和裁剪框计算。
        service = YOLOCropService(detection_interval=1)
        service._probe_video = lambda _path: {
            "width": 4,
            "height": 4,
            "fps": 30.0,
            "frame_count": 1,
            "duration": 1.0,
        }

        box = SimpleNamespace(
            xyxy=[FakeArray([1, 1, 3, 3])],
            conf=[FakeScalar(0.87)],
        )
        model = FakeModel(SimpleNamespace(boxes=[box]))
        service.load_model = lambda: model

        frame_bytes = bytes([0, 1, 2, 3] * 12)
        fake_process = FakeProcess(frame_bytes)
        captured_cmd = {}

        def fake_popen(cmd, stdout=None, stderr=None):
            # 记录解码命令，确认分析路径确实调用了 ffmpeg。
            captured_cmd["cmd"] = cmd
            return fake_process

        with patch("app.services.yolo_crop_service.subprocess.Popen", side_effect=fake_popen):
            crop_boxes, metadata = service.analyze("sample.mp4")

        self.assertEqual(len(crop_boxes), 1)
        self.assertEqual(crop_boxes[0]["frame_index"], 0)
        self.assertFalse(crop_boxes[0]["fallback"])
        self.assertEqual(crop_boxes[0]["confidence"], 0.87)
        self.assertEqual(metadata["analysis_backend"], "ffmpeg")
        self.assertEqual(metadata["detection_model"], "yolo")
        self.assertEqual(metadata["sampled_frames"], 1)
        self.assertEqual(model.calls[0]["classes"], [0])
        self.assertEqual(model.calls[0]["conf"], service.confidence_threshold)
        self.assertIn("select=not(mod(n\\,1))", " ".join(captured_cmd["cmd"]))

    def test_render_builds_ffmpeg_command_for_dynamic_crop(self) -> None:
        # 渲染路径保留过滤器脚本拼装逻辑，只替换最终 ffmpeg 执行。
        service = YOLOCropService()
        service._probe_video = lambda _path: {"width": 1920, "height": 1080, "fps": 25.0, "frame_count": 1, "duration": 1.0}
        crop_boxes = [
            {"frame_index": 0, "x": 48, "y": 96, "w": 540, "h": 960, "confidence": 0.93, "fallback": False},
            {"frame_index": 1, "x": 60, "y": 100, "w": 540, "h": 960, "confidence": 0.91, "fallback": False},
        ]

        fake_result = SimpleNamespace(returncode=0, stderr="")
        captured = {}

        def fake_run(cmd, capture_output=True, text=True):
            # 捕获 ffmpeg 命令，验证输出路径和动态裁剪脚本是否被使用。
            captured["cmd"] = cmd
            return fake_result

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "rendered.mp4"
            with patch("app.services.yolo_crop_service.subprocess.run", side_effect=fake_run):
                service.render("input.mp4", str(output_path), crop_boxes)

            self.assertIn("ffmpeg", captured["cmd"][0])
            self.assertIn("-filter_complex_script", captured["cmd"])
            self.assertIn("[vout]", captured["cmd"])
            self.assertIn(str(output_path), captured["cmd"])
            self.assertFalse(output_path.exists())


if __name__ == "__main__":
    unittest.main()
