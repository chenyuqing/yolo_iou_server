import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from app.services.yolo_crop_service import YOLOCropService


class FakeYOLO:
    """模拟 ultralytics.YOLO，只记录初始化时接收到的模型路径。"""

    def __init__(self, model_path: str) -> None:
        self.model_path = model_path


class TestYOLOCropServiceFailures(unittest.TestCase):
    """覆盖 YOLOCropService 的关键失败路径。"""

    def test_load_model_raises_when_model_is_missing(self) -> None:
        # 模型路径和环境变量都不存在时，服务应明确报错。
        service = YOLOCropService(model_path=None)
        fake_ultralytics = types.ModuleType("ultralytics")
        fake_ultralytics.YOLO = FakeYOLO

        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.dict(sys.modules, {"ultralytics": fake_ultralytics}):
                with patch.object(Path, "cwd", return_value=Path(temp_dir)):
                    with self.assertRaises(RuntimeError) as ctx:
                        service.load_model()

        self.assertIn("No YOLO model found", str(ctx.exception))

    def test_analyze_raises_when_video_probe_fails(self) -> None:
        # 视频探测失败时，分析流程应直接中断并向上抛错。
        service = YOLOCropService()
        service._probe_video = Mock(side_effect=RuntimeError("probe failed"))

        with self.assertRaises(RuntimeError) as ctx:
            service.analyze("sample.mp4")

        self.assertIn("probe failed", str(ctx.exception))

    def test_render_raises_when_ffmpeg_fails(self) -> None:
        # 渲染阶段如果 FFmpeg 返回非零退出码，应把错误信息抛给上层。
        service = YOLOCropService()
        service._probe_video = lambda _path: {"fps": 25.0, "width": 1920, "height": 1080}
        crop_boxes = [
            {"x": 10, "y": 20, "w": 100, "h": 200, "confidence": 0.9, "fallback": False},
            {"x": 12, "y": 24, "w": 100, "h": 200, "confidence": 0.9, "fallback": False},
        ]

        fake_result = SimpleNamespace(returncode=1, stderr="render failed")
        with patch("app.services.yolo_crop_service.subprocess.run", return_value=fake_result):
            with self.assertRaises(RuntimeError) as ctx:
                service.render("input.mp4", "output.mp4", crop_boxes)

        self.assertIn("render failed", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
