from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .schemas import (
    AgreementStats,
    ModelEvaluation,
    ModelPrediction,
    ModelRole,
    PredictionComparisonResponse,
)

MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    role: ModelRole,
    label: str,
    device: torch.device,
) -> Tuple[ModelEvaluation, np.ndarray, np.ndarray]:
    """Evaluate a model on the MNIST test set and return structured metrics + predictions."""
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")

    total_loss = 0.0
    all_preds: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []
    confidences: List[np.ndarray] = []
    entropies: List[np.ndarray] = []

    for images, targets in test_loader:
        images = images.to(device)
        targets = targets.to(device)
        logits = model(images)
        total_loss += float(criterion(logits, targets).item())

        probs = F.softmax(logits, dim=1)
        preds = probs.argmax(dim=1)
        max_conf = probs.max(dim=1).values
        entropy = -(probs * torch.log(probs.clamp(min=1e-9))).sum(dim=1)

        all_preds.append(preds.cpu().numpy())
        all_targets.append(targets.cpu().numpy())
        confidences.append(max_conf.cpu().numpy())
        entropies.append(entropy.cpu().numpy())

    preds_np = np.concatenate(all_preds)
    targets_np = np.concatenate(all_targets)
    conf_np = np.concatenate(confidences)
    ent_np = np.concatenate(entropies)

    n_samples = len(targets_np)
    accuracy = float((preds_np == targets_np).mean() * 100.0)
    avg_loss = float(total_loss / max(n_samples, 1))

    cm = np.zeros((10, 10), dtype=int)
    for t, p in zip(targets_np, preds_np):
        cm[int(t), int(p)] += 1

    per_class_acc: List[float] = []
    per_class_prec: List[float] = []
    per_class_rec: List[float] = []
    for cls in range(10):
        tp = cm[cls, cls]
        total_true = cm[cls, :].sum()
        total_pred = cm[:, cls].sum()
        acc = (tp / total_true * 100.0) if total_true > 0 else 0.0
        prec = (tp / total_pred * 100.0) if total_pred > 0 else 0.0
        rec = acc
        per_class_acc.append(round(float(acc), 2))
        per_class_prec.append(round(float(prec), 2))
        per_class_rec.append(round(float(rec), 2))

    evaluation = ModelEvaluation(
        role=role,
        label=label,
        test_accuracy=round(accuracy, 2),
        test_loss=round(avg_loss, 4),
        avg_confidence=round(float(conf_np.mean() * 100.0), 2),
        avg_entropy=round(float(ent_np.mean()), 4),
        per_class_accuracy=per_class_acc,
        per_class_precision=per_class_prec,
        per_class_recall=per_class_rec,
        confusion_matrix=cm.tolist(),
    )
    return evaluation, preds_np, targets_np


def compute_agreement_stats(
    teacher_preds: np.ndarray,
    kd_preds: np.ndarray,
    baseline_preds: np.ndarray,
    targets: np.ndarray,
) -> AgreementStats:
    teacher_kd_agree = float((teacher_preds == kd_preds).mean() * 100.0)
    teacher_base_agree = float((teacher_preds == baseline_preds).mean() * 100.0)

    kd_ok = kd_preds == targets
    base_ok = baseline_preds == targets

    return AgreementStats(
        teacher_vs_kd_agreement=round(teacher_kd_agree, 2),
        teacher_vs_baseline_agreement=round(teacher_base_agree, 2),
        kd_correct_baseline_wrong=int(np.sum(kd_ok & (~base_ok))),
        baseline_correct_kd_wrong=int(np.sum((~kd_ok) & base_ok)),
        both_correct=int(np.sum(kd_ok & base_ok)),
        both_wrong=int(np.sum((~kd_ok) & (~base_ok))),
    )


@torch.no_grad()
def predict_single_comparison(
    models_map: Dict[ModelRole, Tuple[nn.Module, str]],
    raw_pixels_01: np.ndarray,
    temperature: float,
    device: torch.device,
    true_label: Optional[int] = None,
    sample_index: Optional[int] = None,
) -> PredictionComparisonResponse:
    """Run inference on a single 28x28 grayscale [0,1] image across all three models."""
    normalized = (raw_pixels_01.astype(np.float32) - MNIST_MEAN) / MNIST_STD
    tensor = torch.from_numpy(normalized).reshape(1, 1, 28, 28).to(device)

    predictions: Dict[str, ModelPrediction] = {}
    soft_probs_by_role: Dict[str, torch.Tensor] = {}

    for role, (model, label) in models_map.items():
        model.eval()
        t0 = time.perf_counter()
        logits = model(tensor)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        probs = F.softmax(logits, dim=1)[0]
        soft_probs = F.softmax(logits / temperature, dim=1)[0]
        pred_cls = int(probs.argmax().item())
        conf = float(probs[pred_cls].item() * 100.0)
        entropy = float(-(probs * torch.log(probs.clamp(min=1e-9))).sum().item())

        soft_probs_by_role[role] = soft_probs.cpu()
        predictions[role] = ModelPrediction(
            role=role,
            label=label,
            predicted_class=pred_cls,
            confidence=round(conf, 2),
            entropy=round(entropy, 4),
            inference_ms=round(elapsed_ms, 4),
            logits=[round(float(v), 4) for v in logits[0].cpu().tolist()],
            probabilities=[round(float(v), 6) for v in probs.cpu().tolist()],
            soft_probabilities=[round(float(v), 6) for v in soft_probs.cpu().tolist()],
        )

    teacher_soft = soft_probs_by_role["teacher"].clamp(min=1e-9)
    kd_soft = soft_probs_by_role["student_kd"].clamp(min=1e-9)
    base_soft = soft_probs_by_role["student_baseline"].clamp(min=1e-9)

    kl_kd = float(F.kl_div(kd_soft.log(), teacher_soft, reduction="sum").item())
    kl_base = float(F.kl_div(base_soft.log(), teacher_soft, reduction="sum").item())

    return PredictionComparisonResponse(
        true_label=true_label,
        sample_index=sample_index,
        temperature=temperature,
        image_pixels=[round(float(v), 4) for v in raw_pixels_01.reshape(-1).tolist()],
        predictions=predictions,
        kl_divergence_kd_vs_teacher=round(kl_kd, 6),
        kl_divergence_baseline_vs_teacher=round(kl_base, 6),
    )
