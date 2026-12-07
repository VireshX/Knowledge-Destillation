from __future__ import annotations

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field


StudentVariant = Literal["micro", "compact", "standard"]
ModelRole = Literal["teacher", "student_kd", "student_baseline"]


class TrainRequest(BaseModel):
    teacher_epochs: int = Field(default=4, ge=1, le=20)
    student_epochs: int = Field(default=6, ge=1, le=30)
    temperature: float = Field(default=4.0, ge=1.0, le=20.0)
    alpha: float = Field(default=0.7, ge=0.0, le=1.0)
    learning_rate: float = Field(default=0.001, ge=0.0001, le=0.05)
    batch_size: int = Field(default=128, ge=32, le=512)
    student_variant: StudentVariant = Field(default="compact")
    train_subset: int = Field(default=20000, ge=2000, le=60000)
    retrain_teacher: bool = Field(default=False)


class LayerProfile(BaseModel):
    name: str
    layer_type: str
    output_shape: str
    params: int
    flops: int


class ModelComplexity(BaseModel):
    role: ModelRole
    label: str
    architecture: str
    total_params: int
    trainable_params: int
    size_kb: float
    flops: int
    macs: int
    single_inference_ms: float
    batch_throughput_ips: float
    layers: List[LayerProfile]


class EpochMetric(BaseModel):
    epoch: int
    train_loss: float
    val_loss: float
    train_acc: float
    val_acc: float
    kd_loss: Optional[float] = None
    ce_loss: Optional[float] = None
    elapsed_sec: float = 0.0


class ModelEvaluation(BaseModel):
    role: ModelRole
    label: str
    test_accuracy: float
    test_loss: float
    avg_confidence: float
    avg_entropy: float
    per_class_accuracy: List[float]
    per_class_precision: List[float]
    per_class_recall: List[float]
    confusion_matrix: List[List[int]]


class AgreementStats(BaseModel):
    teacher_vs_kd_agreement: float
    teacher_vs_baseline_agreement: float
    kd_correct_baseline_wrong: int
    baseline_correct_kd_wrong: int
    both_correct: int
    both_wrong: int


class ExperimentSummary(BaseModel):
    run_id: str
    created_at: str
    student_variant: StudentVariant
    temperature: float
    alpha: float
    teacher_epochs: int
    student_epochs: int
    train_subset: int
    teacher_acc: float
    student_kd_acc: float
    student_baseline_acc: float
    kd_gain: float
    param_compression_ratio: float
    flops_reduction_ratio: float
    speedup_ratio: float


class DashboardState(BaseModel):
    has_trained_models: bool
    active_run_id: Optional[str] = None
    config: Dict[str, float | int | str | bool]
    complexities: Dict[str, ModelComplexity]
    histories: Dict[str, List[EpochMetric]]
    evaluations: Dict[str, ModelEvaluation]
    agreement: Optional[AgreementStats] = None
    experiments: List[ExperimentSummary] = []


class TrainingJobStatus(BaseModel):
    job_id: str
    status: Literal["idle", "running", "completed", "failed"]
    stage: str
    progress_pct: float
    current_epoch: int
    total_epochs: int
    message: str
    error: Optional[str] = None
    histories: Dict[str, List[EpochMetric]] = {}


class PredictPixelRequest(BaseModel):
    pixels: List[float] = Field(..., min_length=784, max_length=784)
    temperature: float = Field(default=4.0, ge=1.0, le=20.0)


class SamplePredictRequest(BaseModel):
    sample_index: int = Field(default=0, ge=0, le=9999)
    temperature: float = Field(default=4.0, ge=1.0, le=20.0)


class ModelPrediction(BaseModel):
    role: ModelRole
    label: str
    predicted_class: int
    confidence: float
    entropy: float
    inference_ms: float
    logits: List[float]
    probabilities: List[float]
    soft_probabilities: List[float]


class PredictionComparisonResponse(BaseModel):
    true_label: Optional[int] = None
    sample_index: Optional[int] = None
    temperature: float
    image_pixels: List[float]
    predictions: Dict[str, ModelPrediction]
    kl_divergence_kd_vs_teacher: float
    kl_divergence_baseline_vs_teacher: float
