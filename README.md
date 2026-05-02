# YOLO IoU Server

一个独立的 FastAPI 基础服务，用来完成“YOLO 人体检测 + IoU 跟踪 + 智能裁剪”这条核心链路。

当前版本的目标很明确：

- 接收一个视频文件
- 用 YOLO 检测人体
- 用 IoU 跟踪稳定主体
- 生成可播放的裁剪后视频
- 保留原视频音频
- 对外提供任务状态查询接口

## 项目能力

- 支持视频上传后异步处理
- 支持 YOLO 人体检测
- 支持 IoU 跟踪与裁剪框平滑
- 支持动态裁剪中心更新
- 支持 FFmpeg 输出 MP4
- 支持音频保留，输出为 AAC 音轨
- 支持任务状态查询和结果下载路径查询

## 接口

- `GET /health`
- `POST /v1/jobs`
- `GET /v1/jobs/{job_id}`
- `GET /v1/jobs/{job_id}/result`

### 1. 健康检查

```http
GET /health
```

返回：

```json
{"status":"ok"}
```

### 2. 创建任务

```http
POST /v1/jobs
```

请求方式：

- `multipart/form-data`
- 字段：`file`

返回示例：

```json
{
  "job_id": "9d2f7f5d-0f53-4b9d-a1f7-7c97d4f4dd4c",
  "status": "queued"
}
```

### 3. 查询任务

```http
GET /v1/jobs/{job_id}
```

返回内容包含：

- 任务状态
- 进度百分比
- 输入文件路径
- 输出文件路径
- 是否回退到中心裁剪
- 裁剪框列表
- 元数据

### 4. 查询结果

```http
GET /v1/jobs/{job_id}/result
```

这个接口返回任务结果的原始 JSON，适合前端轮询后直接渲染。

## 目录结构

```text
yolo_iou_server/
├── app/
│   ├── main.py
│   ├── routes.py
│   ├── schemas.py
│   └── services/
│       ├── iou_tracker.py
│       ├── job_service.py
│       └── yolo_crop_service.py
├── tests/
│   └── test_iou_tracker.py
├── pyproject.toml
└── README.md
```

## 环境要求

- Python 3.10+
- `uv`
- FFmpeg
- 可用的 YOLO 模型文件

推荐准备以下条件：

- 本地已有 `models/yolov8n.pt`
- 或者通过环境变量 `YOLO_MODEL_PATH` 指向你的模型文件

## 安装依赖

在项目目录下执行：

```bash
uv sync
```

如果你已经有可用环境，也可以直接使用已有的 Python 运行时。

## 启动服务

```bash
uv run uvicorn app.main:app --reload --port 8011
```

启动后可访问：

- `http://127.0.0.1:8011/health`

## 模型配置

服务启动时会优先读取：

1. 环境变量 `YOLO_MODEL_PATH`
2. 项目根目录下的 `models/yolov8n.pt`

如果两者都不存在，分析阶段会直接报错。

## 处理流程

1. 上传视频文件，创建任务
2. 服务把文件保存到系统临时目录
3. `job_service` 异步执行分析
4. `yolo_crop_service` 调用 FFmpeg 读取视频帧
5. YOLO 检测人体，IoU 跟踪主体
6. 生成裁剪框序列
7. 用 FFmpeg 过滤器脚本完成动态裁剪
8. 输出 MP4，并保留音频轨

## 输出说明

输出文件会生成在系统临时目录下，文件名类似：

```text
<job_id>_cropped.mp4
```

当前实现里：

- 视频编码使用 `libx264`
- 音频编码使用 `aac`
- 输出容器使用 `mp4`
- 任务状态目前是内存态，不做数据库持久化

## 当前限制

- 任务状态还没有接数据库
- 任务重启后，内存中的 job 会丢失
- 当前版本只做单视频任务
- 动态裁剪依赖 FFmpeg 过滤器表达式
- 模型文件必须本地可用，不会自动下载

## 测试方式

### 运行单元测试

```bash
pytest
```

### 手动验证

你可以先截取一个短视频片段，再提交给服务验证处理链路。

例如测试某个一分钟片段时，可以先把原视频裁成一段再上传：

```bash
ffmpeg -y -i 01.mp4 -ss 00:11:00 -t 60 -c copy test_clip.mp4
```

然后将 `test_clip.mp4` 上传到 `POST /v1/jobs`。

## 开发建议

如果后续要继续增强，这个服务最适合往下面三个方向扩展：

1. 增加数据库持久化，保存任务状态和结果
2. 增加下载接口，直接返回输出文件
3. 增加批处理和队列调度，支持更多视频并发处理

