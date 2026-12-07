from __future__ import annotations

import threading
import uuid
from pathlib import Path
from typing import Dict, List

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from .distillation import DistillationManager
from .evaluator import MNIST_MEAN, MNIST_STD, predict_single_comparison
from .models import StudentNet, TeacherNet, profile_model_complexity
from .schemas import (
    DashboardState,
    EpochMetric,
    PredictionComparisonResponse,
    SamplePredictRequest,
    StudentVariant,
    TrainRequest,
    TrainingJobStatus,
    PredictPixelRequest,
)

BASE_DIR = Path(__file__).resolve().parent.parent

app = FastAPI(
    title="MNIST Knowledge Distillation Studio API",
    version="1.0.0",
    description="Interactive Knowledge Distillation backend comparing Teacher and Student CNNs on MNIST.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

manager = DistillationManager(BASE_DIR)

_job_lock = threading.Lock()
_job_status = TrainingJobStatus(
    job_id="none",
    status="idle",
    stage="idle",
    progress_pct=0.0,
    current_epoch=0,
    total_epochs=0,
    message="Ready to run Knowledge Distillation.",
    histories={},
)


def _update_job(
    stage: str,
    progress_pct: float,
    current_epoch: int,
    total_epochs: int,
    message: str,
    histories: Dict[str, List[EpochMetric]],
) -> None:
    with _job_lock:
        _job_status.stage = stage
        _job_status.progress_pct = progress_pct
        _job_status.current_epoch = current_epoch
        _job_status.total_epochs = total_epochs
        _job_status.message = message
        _job_status.histories = {k: list(v) for k, v in histories.items()}


def _run_training_worker(job_id: str, req: TrainRequest) -> None:
    try:
        manager.run_experiment(req, on_progress=_update_job)
        with _job_lock:
            _job_status.status = "completed"
            _job_status.stage = "completed"
            _job_status.progress_pct = 100.0
            _job_status.message = "Training and evaluation complete."
            if manager.state is not None:
                _job_status.histories = manager.state.histories
    except Exception as exc:
        with _job_lock:
            _job_status.status = "failed"
            _job_status.stage = "failed"
            _job_status.error = str(exc)
            _job_status.message = f"Training failed: {exc}"


@app.get("/api/health")
def health() -> Dict[str, object]:
    return {
        "status": "ok",
        "device": str(manager.device),
        "has_trained_models": manager.state is not None,
        "test_samples": len(manager.test_ds),
    }


@app.get("/api/dashboard", response_model=DashboardState)
def get_dashboard() -> DashboardState:
    return manager.get_dashboard_state()


@app.get("/api/complexity-preview")
def complexity_preview(variant: StudentVariant = Query(default="compact")) -> Dict[str, object]:
    teacher = TeacherNet()
    student = StudentNet(variant=variant)
    t_comp = profile_model_complexity(teacher, "teacher", "Teacher CNN")
    s_comp = profile_model_complexity(student, "student_kd", f"Student ({variant})")
    return {
        "teacher": t_comp,
        "student": s_comp,
        "param_compression_ratio": round(t_comp.total_params / max(s_comp.total_params, 1), 2),
        "flops_reduction_ratio": round(t_comp.flops / max(s_comp.flops, 1), 2),
        "size_reduction_ratio": round(t_comp.size_kb / max(s_comp.size_kb, 1e-4), 2),
    }


@app.post("/api/train", response_model=TrainingJobStatus)
def start_training(req: TrainRequest) -> TrainingJobStatus:
    with _job_lock:
        if _job_status.status == "running":
            raise HTTPException(status_code=409, detail="A training job is already running.")
        job_id = uuid.uuid4().hex[:8]
        total_epochs = (
            (req.teacher_epochs if (req.retrain_teacher or manager.teacher is None) else 0)
            + 2 * req.student_epochs
        )
        _job_status.job_id = job_id
        _job_status.status = "running"
        _job_status.stage = "starting"
        _job_status.progress_pct = 0.0
        _job_status.current_epoch = 0
        _job_status.total_epochs = total_epochs
        _job_status.error = None
        _job_status.message = "Initializing MNIST Knowledge Distillation run..."
        _job_status.histories = {}

        thread = threading.Thread(target=_run_training_worker, args=(job_id, req), daemon=True)
        thread.start()
        return _job_status.model_copy(deep=True)


@app.get("/api/train/status", response_model=TrainingJobStatus)
def get_training_status() -> TrainingJobStatus:
    with _job_lock:
        return _job_status.model_copy(deep=True)


@app.get("/api/samples")
def get_sample_digits(limit: int = Query(default=20, ge=5, le=40)) -> Dict[str, object]:
    """Return a balanced list of MNIST test digits for instant exploration."""
    seen_per_digit: Dict[int, int] = {d: 0 for d in range(10)}
    max_per_digit = max(1, limit // 10)
    samples = []

    for idx in range(len(manager.test_ds)):
        img_tensor, label = manager.test_ds[idx]
        lbl = int(label)
        if seen_per_digit[lbl] < max_per_digit:
            seen_per_digit[lbl] += 1
            raw_01 = np.clip(img_tensor.squeeze(0).numpy() * MNIST_STD + MNIST_MEAN, 0.0, 1.0)
            samples.append(
                {
                    "sample_index": idx,
                    "label": lbl,
                    "pixels": [round(float(v), 3) for v in raw_01.reshape(-1).tolist()],
                }
            )
        if len(samples) >= limit:
            break

    return {"samples": samples}


@app.post("/api/predict/sample", response_model=PredictionComparisonResponse)
def predict_sample(req: SamplePredictRequest) -> PredictionComparisonResponse:
    try:
        models_map = manager.get_models_map()
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    img_tensor, label = manager.test_ds[req.sample_index]
    raw_01 = np.clip(img_tensor.squeeze(0).numpy() * MNIST_STD + MNIST_MEAN, 0.0, 1.0)
    return predict_single_comparison(
        models_map=models_map,
        raw_pixels_01=raw_01,
        temperature=req.temperature,
        device=manager.device,
        true_label=int(label),
        sample_index=req.sample_index,
    )


@app.post("/api/predict/pixels", response_model=PredictionComparisonResponse)
def predict_pixels(req: PredictPixelRequest) -> PredictionComparisonResponse:
    try:
        models_map = manager.get_models_map()
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    arr = np.clip(np.array(req.pixels, dtype=np.float32), 0.0, 1.0).reshape(28, 28)
    return predict_single_comparison(
        models_map=models_map,
        raw_pixels_01=arr,
        temperature=req.temperature,
        device=manager.device,
    )


@app.get("/api/report/download")
def download_report(format: str = Query(default="rtf")) -> FileResponse:
    if format == "md":
        report_path = BASE_DIR / "mit_vpu_project_report.md"
        media = "text/markdown; charset=utf-8"
        fname = "mit_vpu_project_report.md"
    else:
        report_path = BASE_DIR / "mit_vpu_project_report.rtf"
        media = "application/rtf"
        fname = "mit_vpu_project_report.rtf"
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="Project report file not found.")
    return FileResponse(
        path=report_path,
        media_type=media,
        filename=fname,
    )
