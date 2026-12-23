"""
PatchLens FastAPI Server
------------------------
Serves the modern zero-build inspection studio UI and exposes clean REST APIs
for managing the DINOv2 PatchCore memory bank, loading procedural demo suites,
configuring resolution/coreset/k-NN parameters, and inspecting query images.
"""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from .engine import AnomalyEngine
from .samples import DATASET_CATALOG, generate_dataset, list_datasets


ROOT_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = ROOT_DIR / "static"

app = FastAPI(title="PatchLens API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = AnomalyEngine()


class ConfigPayload(BaseModel):
    img_size: Optional[int] = None
    fusion_mode: Optional[str] = None
    keep_ratio: Optional[float] = None
    k_neighbors: Optional[int] = None


def _read_upload_image(upload: UploadFile) -> Image.Image:
    raw = upload.file.read()
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
        return img.convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image '{upload.filename}': {exc}") from exc


@app.get("/api/health")
def health():
    return {"ok": True, "status": engine.get_status()}


@app.get("/api/status")
def status():
    return engine.get_status()


@app.post("/api/warmup")
def warmup():
    """Pre-load the DINOv2 model weights explicitly (shows progress in UI)."""
    try:
        engine.ensure_model(engine.state.img_size)
        return {"ok": True, "status": engine.get_status()}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to load DINOv2 model: {exc}") from exc


@app.get("/api/datasets")
def get_datasets():
    return {"datasets": list_datasets()}


@app.post("/api/datasets/{dataset_id}/load")
def load_dataset(dataset_id: str, auto_inspect: bool = True):
    """
    Generate and enroll 3 normal reference images for a demo suite, and optionally
    return pre-inspected results for all query images in that suite!
    """
    if dataset_id not in DATASET_CATALOG:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found")
    try:
        refs, queries = generate_dataset(dataset_id)
        ref_payload = engine.add_references(refs, replace=True, dataset_name=dataset_id)
        results = []
        if auto_inspect:
            for fname, qimg, label in queries:
                res = engine.inspect_image(fname, qimg)
                res["ground_truth"] = label
                results.append(res)
        return {
            "dataset_id": dataset_id,
            "references": ref_payload["references"],
            "status": ref_payload["status"],
            "results": results,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/references")
def get_references():
    return engine.get_references_payload()


@app.post("/api/references")
def upload_references(
    files: List[UploadFile] = File(...),
    replace: bool = Form(False),
):
    if not files:
        raise HTTPException(status_code=400, detail="No image files uploaded")
    images = [(f.filename or "reference.png", _read_upload_image(f)) for f in files]
    try:
        return engine.add_references(images, replace=replace, dataset_name="custom" if replace else None)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.delete("/api/references/{ref_id}")
def delete_reference(ref_id: str):
    return engine.remove_reference(ref_id)


@app.delete("/api/references")
def clear_all_references():
    return {"status": engine.clear_references(), "references": []}


@app.post("/api/config")
def update_config(payload: ConfigPayload):
    try:
        st = engine.update_config(
            img_size=payload.img_size,
            fusion_mode=payload.fusion_mode,
            keep_ratio=payload.keep_ratio,
            k_neighbors=payload.k_neighbors,
        )
        return {"status": st}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/inspect")
def inspect_images(
    files: List[UploadFile] = File(...),
    threshold: Optional[float] = Form(None),
    smooth_sigma: float = Form(0.9),
):
    if not files:
        raise HTTPException(status_code=400, detail="No query images provided")
    if engine.get_status()["reference_count"] == 0:
        raise HTTPException(
            status_code=400,
            detail="Add at least 1 normal reference image (or load a demo suite) first.",
        )
    results = []
    try:
        for f in files:
            img = _read_upload_image(f)
            res = engine.inspect_image(
                f.filename or "query.png",
                img,
                threshold=threshold,
                smooth_sigma=smooth_sigma,
            )
            results.append(res)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {"results": results, "status": engine.get_status()}


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return JSONResponse({"message": "PatchLens UI not found. Build static/index.html first."}, status_code=500)
    return FileResponse(str(index_path))
