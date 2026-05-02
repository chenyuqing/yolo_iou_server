import asyncio
import io
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace


def _install_test_stubs() -> None:
    """注入最小桩模块，避免单元测试依赖外部 Web 框架安装情况。"""
    try:
        import fastapi  # noqa: F401
        return
    except ModuleNotFoundError:
        pass

    fastapi_stub = types.ModuleType("fastapi")

    class UploadFile:  # noqa: D401
        """只保留类型名，满足被测模块的导入需求。"""

    fastapi_stub.UploadFile = UploadFile
    sys.modules["fastapi"] = fastapi_stub

    schemas_stub = types.ModuleType("app.schemas")

    class CropBox:
        """把字典式裁剪框转换成带属性的对象，模拟响应模型。"""

        def __init__(self, **kwargs) -> None:
            self.__dict__.update(kwargs)

    class JobDetailResponse:
        """模拟任务详情响应对象，只保留测试需要的字段。"""

        def __init__(self, **kwargs) -> None:
            self.__dict__.update(kwargs)
            self.crop_boxes = [
                box if hasattr(box, "x") else CropBox(**box) for box in kwargs.get("crop_boxes", [])
            ]

    schemas_stub.CropBox = CropBox
    schemas_stub.JobDetailResponse = JobDetailResponse
    sys.modules["app.schemas"] = schemas_stub


_install_test_stubs()

from app.services.job_service import JobService


class FakeCropService:
    """提供一个可控的假裁剪服务，避免单元测试触发 FFmpeg 和 YOLO。"""

    def __init__(self, analyze_result=None, analyze_error=None) -> None:
        self.analyze_result = analyze_result
        self.analyze_error = analyze_error
        self.render_calls = []

    def analyze(self, input_path: str):
        # 这里模拟分析阶段，必要时直接抛出异常，用来覆盖失败分支。
        if self.analyze_error is not None:
            raise self.analyze_error
        return self.analyze_result

    def render(self, input_path: str, output_path: str, crop_boxes):
        # 这里只记录渲染参数，不做真实视频处理。
        self.render_calls.append(
            {
                "input_path": input_path,
                "output_path": output_path,
                "crop_boxes": crop_boxes,
            }
        )
        Path(output_path).write_bytes(b"rendered-video")


class TestJobService(unittest.TestCase):
    """覆盖任务创建、处理和结果读取的核心流程。"""

    def setUp(self) -> None:
        # 使用独立临时目录，避免测试污染系统临时目录。
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.service = JobService()
        self.service.base_dir = Path(self.temp_dir.name)
        self.service.base_dir.mkdir(parents=True, exist_ok=True)
        self.service.output_dir = Path(self.temp_dir.name) / "outputs"
        self.service.output_dir.mkdir(parents=True, exist_ok=True)

    def _make_upload(self, filename: str = "sample.mp4", payload: bytes = b"video-bytes"):
        # 这里用最小对象模拟 UploadFile，只保留 create_job 需要的属性。
        return SimpleNamespace(filename=filename, file=io.BytesIO(payload))

    def test_create_job_saves_upload_and_registers_state(self) -> None:
        # 验证创建任务时会落盘上传文件，并在内存中登记任务状态。
        upload = self._make_upload("../evil.mp4", b"abc123")

        job_id = asyncio.run(self.service.create_job(upload))

        self.assertIn(job_id, self.service.jobs)
        job = self.service.jobs[job_id]
        self.assertEqual(job.status, "queued")
        self.assertTrue(job.input_path)
        self.assertTrue(Path(job.input_path).exists())
        self.assertTrue(str(job.input_path).startswith(str(self.service.base_dir)))
        self.assertNotIn("..", Path(job.input_path).name)

    def test_process_job_updates_success_state(self) -> None:
        # 验证正常处理时，任务会经历分析、渲染并最终进入完成态。
        upload = self._make_upload()
        job_id = asyncio.run(self.service.create_job(upload))
        fake_crop_service = FakeCropService(
            analyze_result=(
                [
                    {
                        "frame_index": 0,
                        "x": 12,
                        "y": 18,
                        "w": 320,
                        "h": 480,
                        "confidence": 0.91,
                        "fallback": False,
                    }
                ],
                {"fps": 25.0, "frame_count": 100, "source_width": 1920, "source_height": 1080},
            )
        )
        self.service.crop_service = fake_crop_service

        asyncio.run(self.service.process_job(job_id))
        job = self.service.jobs[job_id]

        self.assertEqual(job.status, "completed")
        self.assertEqual(job.progress, 100)
        self.assertIsNotNone(job.output_path)
        self.assertFalse(Path(job.input_path).exists())
        self.assertTrue(Path(job.output_path).exists())
        self.assertTrue(str(job.output_path).startswith(str(self.service.output_dir)))
        self.assertEqual(job.fallback_used, False)
        self.assertEqual(job.metadata["render_backend"], "ffmpeg")
        self.assertEqual(job.metadata["audio_mode"], "aac")
        self.assertTrue(job.metadata["audio_preserved"])
        self.assertEqual(len(fake_crop_service.render_calls), 1)
        self.assertEqual(fake_crop_service.render_calls[0]["input_path"], job.input_path)
        self.assertEqual(fake_crop_service.render_calls[0]["crop_boxes"], job.crop_boxes)

        detail = self.service.get_job(job_id)
        self.assertEqual(detail.job_id, job_id)
        self.assertEqual(detail.status, "completed")
        self.assertEqual(detail.progress, 100)
        self.assertEqual(detail.crop_boxes[0].x, 12)

        payload = self.service.get_result_payload(job_id)
        self.assertEqual(payload["job_id"], job_id)
        self.assertEqual(payload["status"], "completed")
        self.assertEqual(payload["output_path"], job.output_path)

    def test_process_job_marks_failure_when_analysis_raises(self) -> None:
        # 验证分析阶段失败时，任务会被标记为失败并返回错误信息。
        upload = self._make_upload()
        job_id = asyncio.run(self.service.create_job(upload))
        self.service.crop_service = FakeCropService(analyze_error=RuntimeError("analysis failed"))

        asyncio.run(self.service.process_job(job_id))
        job = self.service.jobs[job_id]

        self.assertEqual(job.status, "failed")
        self.assertEqual(job.progress, 10)
        self.assertIn("analysis failed", job.error or "")
        self.assertTrue(job.fallback_used)
        self.assertFalse(Path(job.input_path).exists())
        self.assertEqual(job.crop_boxes, [])
        self.assertIsNone(job.output_path)

    def test_cleanup_job_files_removes_output_when_requested(self) -> None:
        # 验证显式清理接口可以在结果使用完毕后删除输出文件。
        upload = self._make_upload()
        job_id = asyncio.run(self.service.create_job(upload))
        fake_crop_service = FakeCropService(
            analyze_result=(
                [
                    {
                        "frame_index": 0,
                        "x": 12,
                        "y": 18,
                        "w": 320,
                        "h": 480,
                        "confidence": 0.91,
                        "fallback": False,
                    }
                ],
                {"fps": 25.0, "frame_count": 100, "source_width": 1920, "source_height": 1080},
            )
        )
        self.service.crop_service = fake_crop_service

        asyncio.run(self.service.process_job(job_id))
        job = self.service.jobs[job_id]

        self.assertTrue(job.output_path)
        self.assertTrue(Path(job.output_path).exists())

        self.service.cleanup_job_files(job_id, remove_output=True)

        self.assertFalse(Path(job.input_path).exists())
        self.assertFalse(Path(job.output_path).exists())
        # 再执行一次应当保持幂等，不会因为文件已经删除而抛错。
        self.service.cleanup_job_files(job_id, remove_output=True)


if __name__ == "__main__":
    unittest.main()
