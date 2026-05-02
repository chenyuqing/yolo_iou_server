import tempfile
import time
import unittest
from pathlib import Path

try:
    from fastapi.testclient import TestClient
    from app.main import app as fastapi_app
    from app.routes import router as app_router
    from app.services.job_service import JobService

    HAS_FASTAPI = True
except ModuleNotFoundError:
    TestClient = None
    fastapi_app = None
    app_router = None
    JobService = None
    HAS_FASTAPI = False


class FakeCropService:
    """模拟真实裁剪服务的成功路径，避免测试依赖 FFmpeg 和 YOLO。"""

    def __init__(self, expected_payload: bytes) -> None:
        self.expected_payload = expected_payload
        self.analyze_calls: list[str] = []
        self.render_calls: list[dict[str, object]] = []

    def analyze(self, input_path: str):
        # 读取上传文件，确认路由到任务编排这一段确实落了盘。
        self.analyze_calls.append(input_path)
        with open(input_path, "rb") as handle:
            payload = handle.read()
        if payload != self.expected_payload:
            raise RuntimeError("uploaded payload mismatch")

        crop_boxes = [
            {
                "frame_index": 0,
                "x": 48,
                "y": 96,
                "w": 540,
                "h": 960,
                "confidence": 0.93,
                "fallback": False,
            }
        ]
        metadata = {
            "fps": 25.0,
            "frame_count": 100,
            "source_width": 1920,
            "source_height": 1080,
            "sample_step": 10,
            "sampled_frames": 1,
            "analysis_backend": "ffmpeg",
            "detection_model": "yolo",
        }
        return crop_boxes, metadata

    def render(self, input_path: str, output_path: str, crop_boxes):
        # 模拟渲染输出文件，确保后续查询可以验证产物路径存在。
        self.render_calls.append(
            {
                "input_path": input_path,
                "output_path": output_path,
                "crop_boxes": crop_boxes,
            }
        )
        Path(output_path).write_bytes(b"rendered-video")


@unittest.skipUnless(HAS_FASTAPI, "需要 fastapi 才能运行路由集成测试")
class TestRoutesIntegration(unittest.TestCase):
    """通过 TestClient 走完整的 HTTP 路由链路。"""

    def setUp(self) -> None:
        # 使用独立临时目录和真实 JobService，验证上传、状态流转和结果查询。
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.original_job_service = __import__("app.routes", fromlist=["job_service"]).job_service
        self.service = JobService()
        self.service.base_dir = Path(self.temp_dir.name)
        self.service.base_dir.mkdir(parents=True, exist_ok=True)
        self.service.output_dir = Path(self.temp_dir.name) / "outputs"
        self.service.output_dir.mkdir(parents=True, exist_ok=True)
        self.fake_payload = b"route-integration-video"
        self.service.crop_service = FakeCropService(self.fake_payload)

        import app.routes as routes_module

        self.routes_module = routes_module
        self.routes_module.job_service = self.service
        self.client = TestClient(fastapi_app)

    def tearDown(self) -> None:
        # 恢复模块级单例，避免影响其他测试文件。
        self.routes_module.job_service = self.original_job_service

    def _wait_for_completed(self, job_id: str) -> dict:
        # 后台任务通常会很快完成，这里短轮询一次，保证测试对异步调度更稳。
        deadline = time.time() + 2.0
        last_payload = {}
        while time.time() < deadline:
            response = self.client.get(f"/v1/jobs/{job_id}")
            self.assertEqual(response.status_code, 200)
            payload = response.json()
            last_payload = payload
            if payload["status"] == "completed":
                return payload
            time.sleep(0.05)
        self.fail(f"job {job_id} did not reach completed state: {last_payload}")

    def test_job_lifecycle_through_http(self) -> None:
        # 从上传、分析、渲染到结果查询，验证整个 HTTP 链路都能闭环。
        response = self.client.post(
            "/v1/jobs",
            files={"file": ("sample.mp4", self.fake_payload, "video/mp4")},
        )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "queued")
        self.assertTrue(body["job_id"])

        job_id = body["job_id"]
        detail = self._wait_for_completed(job_id)
        self.assertEqual(detail["status"], "completed")
        self.assertEqual(detail["progress"], 100)
        self.assertFalse(detail["fallback_used"])
        self.assertEqual(len(detail["crop_boxes"]), 1)
        self.assertFalse(Path(detail["input_path"]).exists())
        self.assertTrue(Path(detail["output_path"]).exists())
        self.assertTrue(str(detail["output_path"]).startswith(str(self.service.output_dir)))

        result_response = self.client.get(f"/v1/jobs/{job_id}/result")
        self.assertEqual(result_response.status_code, 200)
        result_body = result_response.json()
        self.assertEqual(result_body["job_id"], job_id)
        self.assertEqual(result_body["status"], "completed")
        self.assertEqual(result_body["metadata"]["render_backend"], "ffmpeg")
        self.assertEqual(result_body["metadata"]["audio_mode"], "aac")
        self.assertTrue(result_body["metadata"]["audio_preserved"])

        self.assertEqual(self.service.crop_service.analyze_calls, [detail["input_path"]])
        self.assertEqual(len(self.service.crop_service.render_calls), 1)
        self.assertEqual(self.service.crop_service.render_calls[0]["input_path"], detail["input_path"])

    def test_missing_job_returns_404_over_http(self) -> None:
        # 真实 HTTP 请求下，缺失任务也应返回 404。
        response = self.client.get("/v1/jobs/does-not-exist")
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["detail"], "job not found")

        response = self.client.get("/v1/jobs/does-not-exist/result")
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["detail"], "job not found")


if __name__ == "__main__":
    unittest.main()
