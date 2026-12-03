"""CineMind FastAPI 服务（可选模式）。

安装可选依赖后启动：
    pip install fastapi uvicorn python-multipart
    python -m app.api
接口：
    POST /api/v1/analyze   表单字段: file
    POST /api/v1/grade     表单字段: file, instruction?, style?, intensity?, scene_json?
    POST /api/v1/evaluate  表单字段: original, graded
    POST /api/v1/refine    表单字段: file, feedback, style?
    GET  /api/v1/health
    GET  /files/{name}     结果文件下载（StaticFiles）

文件通过受控临时目录中转，不暴露服务器绝对路径；
服务关闭时自动清理整个临时目录。
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import uuid
from contextlib import asynccontextmanager

try:
    from fastapi import FastAPI, File, Form, UploadFile
    from fastapi.responses import JSONResponse
    from fastapi.staticfiles import StaticFiles
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "FastAPI 模式需要可选依赖：pip install fastapi uvicorn python-multipart"
    ) from exc

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.vision_protocol import load_vision_scene
from agent.workflow import run_pipeline
from tools.analyze_image import analyze
from tools.evaluate_result import evaluate_pair
from tools.refine_grading import refine

TMP_DIR = tempfile.mkdtemp(prefix="cinemind_")
OUT_DIR = os.path.join(TMP_DIR, "output")
UPLOAD_DIR = os.path.join(TMP_DIR, "upload")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    # 服务关闭：清理整个临时目录，兑现"临时文件用后清理"
    shutil.rmtree(TMP_DIR, ignore_errors=True)


app = FastAPI(title="CineMind API", version="0.1.0", lifespan=lifespan)
# 结果文件静态服务：避免 /files/xxx 404
app.mount("/files", StaticFiles(directory=OUT_DIR), name="files")


def _save_upload(upload: UploadFile) -> str:
    suffix = os.path.splitext(upload.filename or "image.jpg")[1] or ".jpg"
    path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex}{suffix}")
    with open(path, "wb") as f:
        shutil.copyfileobj(upload.file, f)
    return path


def _public_report(report: dict) -> dict:
    """把绝对路径换成受控 /files 引用，并移除服务器绝对路径。"""
    for key in ("result_image", "comparison_image"):
        if report.get(key):
            report[key] = f"/files/{os.path.basename(report[key])}"
    report.pop("input", None)
    return report


@app.get("/api/v1/health")
def health() -> dict:
    return {"status": "ok", "service": "cinemind", "version": "0.1.0"}


@app.post("/api/v1/analyze")
async def api_analyze(file: UploadFile = File(...)):
    path = _save_upload(file)
    try:
        return JSONResponse(analyze(path))
    finally:
        try:
            os.remove(path)  # 上传的输入用后清理
        except OSError:
            pass


@app.post("/api/v1/grade")
async def api_grade(file: UploadFile = File(...),
                    instruction: str = Form(default=""),
                    style: str = Form(default=""),
                    intensity: float | None = Form(default=None),
                    scene_json: str = Form(default="")):
    path = _save_upload(file)
    try:
        vision = None
        if scene_json.strip():
            try:
                vision = load_vision_scene(scene_json)
            except (ValueError, FileNotFoundError) as exc:
                return JSONResponse({"status": "failed",
                                     "error": f"scene_json 解析失败: {exc}"},
                                    status_code=400)
        report = run_pipeline(
            path,
            instruction=instruction or None,
            style=style or None,
            intensity=intensity,
            out_dir=OUT_DIR,
            vision_scene=vision,
        )
        return JSONResponse(_public_report(report))
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


@app.post("/api/v1/evaluate")
async def api_evaluate(original: UploadFile = File(...),
                       graded: UploadFile = File(...),
                       protect_skin: bool = Form(default=True)):
    po = _save_upload(original)
    pg = _save_upload(graded)
    try:
        return JSONResponse(evaluate_pair(po, pg, protect_skin=protect_skin))
    finally:
        for p in (po, pg):
            try:
                os.remove(p)
            except OSError:
                pass


@app.post("/api/v1/refine")
async def api_refine(file: UploadFile = File(...),
                     feedback: str = Form(...),
                     style: str = Form(default=""),
                     scene_json: str = Form(default="")):
    path = _save_upload(file)
    try:
        vision = None
        if scene_json.strip():
            try:
                vision = load_vision_scene(scene_json)
            except (ValueError, FileNotFoundError) as exc:
                return JSONResponse({"status": "failed",
                                     "error": f"scene_json 解析失败: {exc}"},
                                    status_code=400)
        report = refine(path, feedback, style or None, out_dir=OUT_DIR,
                        vision_scene=vision)
        return JSONResponse(_public_report(report))
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.api:app", host="127.0.0.1", port=8000, reload=False)
