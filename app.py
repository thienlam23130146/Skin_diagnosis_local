import os
from contextlib import asynccontextmanager

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from pipeline import SkinDiagnosisPipeline

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
STATIC_DIR = os.path.join(BASE_DIR, "static")
MAX_FILE_SIZE_BYTES = 15 * 1024 * 1024  # 15 MB

pipeline_instance: SkinDiagnosisPipeline | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline_instance
    pipeline_instance = SkinDiagnosisPipeline(MODELS_DIR)
    yield
    pipeline_instance = None


app = FastAPI(
    title="Skin Lesion Classification - Local Web",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
async def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/api/health")
async def health():
    if pipeline_instance is None:
        raise HTTPException(status_code=503, detail="Mô hình chưa sẵn sàng.")
    return pipeline_instance.get_metadata()


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    if pipeline_instance is None:
        raise HTTPException(status_code=503, detail="Mô hình chưa được nạp.")

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Tệp tải lên rỗng.")
    if len(contents) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(status_code=400, detail="Tệp ảnh vượt quá giới hạn 15 MB.")

    np_arr = np.frombuffer(contents, np.uint8)
    img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise HTTPException(
            status_code=400,
            detail="Không thể đọc tệp ảnh. Vui lòng chọn ảnh JPG, PNG, BMP hoặc WEBP hợp lệ.",
        )

    result = await run_in_threadpool(pipeline_instance.predict, img_bgr)
    result["filename"] = file.filename or "image.png"
    return result


if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)