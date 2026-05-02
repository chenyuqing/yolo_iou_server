import asyncio
import sys
import types
import unittest
from types import SimpleNamespace


def _install_test_stubs() -> None:
    """注入最小桩模块，保证路由模块可以在精简环境里导入。"""
    try:
        import fastapi  # noqa: F401
        return
    except ModuleNotFoundError:
        pass

    fastapi_stub = types.ModuleType("fastapi")
    sys.modules["fastapi"] = fastapi_stub

    class HTTPException(Exception):
        """模拟 FastAPI 的 HTTPException。"""

        def __init__(self, status_code: int, detail: str) -> None:
            super().__init__(detail)
            self.status_code = status_code
            self.detail = detail

    class BackgroundTasks:
        """记录后台任务，便于测试断言任务是否被正确加入。"""

        def __init__(self) -> None:
            self.tasks = []

        def add_task(self, func, *args, **kwargs) -> None:
            self.tasks.append((func, args, kwargs))

    class APIRouter:
        """提供装饰器接口，并记录路由路径。"""

        def __init__(self) -> None:
            self.routes = []

        def _register(self, method: str, path: str, **kwargs):
            def decorator(func):
                self.routes.append(SimpleNamespace(path=path, methods={method}, endpoint=func, kwargs=kwargs))
                return func

            return decorator

        def get(self, path: str, **kwargs):
            return self._register("GET", path, **kwargs)

        def post(self, path: str, **kwargs):
            return self._register("POST", path, **kwargs)

    def File(*args, **kwargs):
        """占位函数，只满足函数签名导入需要。"""
        return None

    fastapi_stub.HTTPException = HTTPException
    fastapi_stub.BackgroundTasks = BackgroundTasks
    fastapi_stub.APIRouter = APIRouter
    fastapi_stub.File = File
    fastapi_stub.UploadFile = type("UploadFile", (), {})

    schemas_stub = types.ModuleType("app.schemas")
    sys.modules["app.schemas"] = schemas_stub

    class JobCreateResponse:
        """模拟创建任务的响应模型。"""

        def __init__(self, **kwargs) -> None:
            self.__dict__.update(kwargs)

    class CropBox:
        """模拟裁剪框对象。"""

        def __init__(self, **kwargs) -> None:
            self.__dict__.update(kwargs)

    class JobDetailResponse:
        """模拟任务详情响应模型。"""

        def __init__(self, **kwargs) -> None:
            self.__dict__.update(kwargs)
            self.crop_boxes = [
                box if hasattr(box, "x") else CropBox(**box) for box in kwargs.get("crop_boxes", [])
            ]

    schemas_stub.JobCreateResponse = JobCreateResponse
    schemas_stub.CropBox = CropBox
    schemas_stub.JobDetailResponse = JobDetailResponse


_install_test_stubs()

from app.routes import get_job, get_result, health, router


class FakeJobService:
    """提供可控的任务服务，用来验证路由层行为。"""

    def __init__(self) -> None:
        self.created_files = []
        self.process_calls = []

    async def create_job(self, file) -> str:
        # 这里记录上传文件对象，便于断言路由把文件传给了服务层。
        self.created_files.append(file)
        return "job-123"

    async def process_job(self, job_id: str) -> None:
        # 这里不做真实处理，只记录后台任务调度参数。
        self.process_calls.append(job_id)

    def get_job(self, job_id: str):
        # 返回一个可检查的任务详情对象。
        return SimpleNamespace(job_id=job_id, status="completed", progress=100, crop_boxes=[], metadata={})

    def get_result_payload(self, job_id: str) -> dict:
        # 返回原始结果 payload，便于验证路由透传。
        return {"job_id": job_id, "status": "completed"}


class TestRoutes(unittest.TestCase):
    """覆盖健康检查、任务创建和结果查询的路由契约。"""

    def setUp(self) -> None:
        # 每个用例都替换成独立的假服务，避免相互污染。
        import app.routes as routes_module

        self.routes_module = routes_module
        self.original_job_service = routes_module.job_service
        self.fake_service = FakeJobService()
        routes_module.job_service = self.fake_service

    def tearDown(self) -> None:
        # 测试结束后恢复原始服务实例，避免影响其他测试。
        self.routes_module.job_service = self.original_job_service

    def test_health_returns_ok(self) -> None:
        # 健康检查应返回固定状态对象。
        self.assertEqual(health(), {"status": "ok"})

    def test_router_has_expected_endpoints(self) -> None:
        # 验证路由对象已注册所需的接口路径。
        paths = {getattr(route, "path", None) for route in getattr(router, "routes", [])}
        self.assertTrue({"/health", "/v1/jobs", "/v1/jobs/{job_id}", "/v1/jobs/{job_id}/result"}.issubset(paths))

    def test_create_job_schedules_background_task(self) -> None:
        # 创建任务时应返回 queued，并把后台处理任务加入队列。
        background_tasks = sys.modules["fastapi"].BackgroundTasks()
        file = SimpleNamespace(filename="demo.mp4", file=SimpleNamespace())

        response = asyncio.run(self.routes_module.create_job(background_tasks, file=file))

        self.assertEqual(response.job_id, "job-123")
        self.assertEqual(response.status, "queued")
        self.assertEqual(len(self.fake_service.created_files), 1)
        self.assertEqual(self.fake_service.created_files[0], file)
        self.assertEqual(len(background_tasks.tasks), 1)
        task = background_tasks.tasks[0]
        func = getattr(task, "func", None)
        args = getattr(task, "args", None)
        kwargs = getattr(task, "kwargs", None)
        if func is None:
            func, args, kwargs = task
        self.assertEqual(func.__name__, "process_job")
        self.assertEqual(args, ("job-123",))
        self.assertEqual(kwargs, {})

    def test_get_job_returns_detail_response(self) -> None:
        # 查询任务应直接返回服务层提供的详情对象。
        detail = get_job("job-123")
        self.assertEqual(detail.job_id, "job-123")
        self.assertEqual(detail.status, "completed")
        self.assertEqual(detail.progress, 100)

    def test_get_result_returns_payload(self) -> None:
        # 查询结果应返回原始 payload。
        payload = get_result("job-123")
        self.assertEqual(payload, {"job_id": "job-123", "status": "completed"})

    def test_missing_job_raises_http_404(self) -> None:
        # 当服务层找不到任务时，路由层应转换为 404。
        def raise_key_error(job_id: str):
            raise KeyError(job_id)

        self.fake_service.get_job = raise_key_error
        self.fake_service.get_result_payload = raise_key_error

        with self.assertRaises(self.routes_module.HTTPException) as ctx:
            get_job("missing")
        self.assertEqual(ctx.exception.status_code, 404)
        self.assertEqual(ctx.exception.detail, "job not found")

        with self.assertRaises(self.routes_module.HTTPException) as ctx:
            get_result("missing")
        self.assertEqual(ctx.exception.status_code, 404)
        self.assertEqual(ctx.exception.detail, "job not found")


if __name__ == "__main__":
    unittest.main()
