from __future__ import annotations

import copy
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

from .evaluator import MNIST_MEAN, MNIST_STD, compute_agreement_stats, evaluate_model
from .models import StudentNet, TeacherNet, profile_model_complexity
from .schemas import (
    DashboardState,
    EpochMetric,
    ExperimentSummary,
    StudentVariant,
    TrainRequest,
)

ProgressCallback = Callable[[str, float, int, int, str, Dict[str, List[EpochMetric]]], None]


def get_mnist_datasets(data_dir: Path) -> Tuple[datasets.MNIST, datasets.MNIST]:
    data_dir.mkdir(parents=True, exist_ok=True)
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
        ]
    )
    train_ds = datasets.MNIST(root=str(data_dir), train=True, download=True, transform=transform)
    test_ds = datasets.MNIST(root=str(data_dir), train=False, download=True, transform=transform)
    return train_ds, test_ds


def _ds_to_tensors(ds: datasets.MNIST) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pre-normalize uint8 MNIST data into float32 tensors once to avoid PIL overhead per epoch."""
    x = ((ds.data.float().unsqueeze(1) / 255.0) - MNIST_MEAN) / MNIST_STD
    y = ds.targets.long()
    return x, y


def _eval_epoch(
    model: nn.Module,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    device: torch.device,
    batch_size: int = 512,
) -> Tuple[float, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    correct = 0
    total = val_x.size(0)
    with torch.no_grad():
        for start in range(0, total, batch_size):
            xb = val_x[start : start + batch_size].to(device)
            yb = val_y[start : start + batch_size].to(device)
            logits = model(xb)
            total_loss += float(criterion(logits, yb).item())
            correct += int((logits.argmax(dim=1) == yb).sum().item())
    return total_loss / max(total, 1), (correct / max(total, 1)) * 100.0


def train_standard_model(
    model: nn.Module,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    role_label: str,
    histories: Dict[str, List[EpochMetric]],
    history_key: str,
    progress_offset: float,
    progress_span: float,
    total_global_epochs: int,
    completed_global_epochs: int,
    on_progress: Optional[ProgressCallback] = None,
) -> List[EpochMetric]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    criterion = nn.CrossEntropyLoss()

    history: List[EpochMetric] = []
    histories[history_key] = history
    n_samples = train_x.size(0)

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        perm = torch.randperm(n_samples)
        running_loss = 0.0
        correct = 0

        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            images = train_x[idx].to(device)
            targets = train_y[idx].to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            bs = images.size(0)
            running_loss += float(loss.item()) * bs
            correct += int((logits.argmax(dim=1) == targets).sum().item())

        scheduler.step()
        train_loss = running_loss / max(n_samples, 1)
        train_acc = (correct / max(n_samples, 1)) * 100.0
        val_loss, val_acc = _eval_epoch(model, val_x, val_y, device)
        elapsed = time.perf_counter() - t0

        metric = EpochMetric(
            epoch=epoch,
            train_loss=round(train_loss, 4),
            val_loss=round(val_loss, 4),
            train_acc=round(train_acc, 2),
            val_acc=round(val_acc, 2),
            ce_loss=round(train_loss, 4),
            elapsed_sec=round(elapsed, 2),
        )
        history.append(metric)

        if on_progress is not None:
            pct = progress_offset + (epoch / max(epochs, 1)) * progress_span
            on_progress(
                history_key,
                round(pct, 1),
                completed_global_epochs + epoch,
                total_global_epochs,
                f"{role_label} - Epoch {epoch}/{epochs} (Val Acc: {val_acc:.2f}%)",
                histories,
            )

    return history


@torch.no_grad()
def _precompute_teacher_logits(
    teacher: nn.Module,
    train_x: torch.Tensor,
    device: torch.device,
    batch_size: int = 512,
) -> torch.Tensor:
    teacher.eval()
    chunks: List[torch.Tensor] = []
    for start in range(0, train_x.size(0), batch_size):
        xb = train_x[start : start + batch_size].to(device)
        chunks.append(teacher(xb).cpu())
    return torch.cat(chunks, dim=0)


def train_distilled_student(
    student: nn.Module,
    teacher: nn.Module,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    epochs: int,
    batch_size: int,
    lr: float,
    temperature: float,
    alpha: float,
    device: torch.device,
    histories: Dict[str, List[EpochMetric]],
    progress_offset: float,
    progress_span: float,
    total_global_epochs: int,
    completed_global_epochs: int,
    on_progress: Optional[ProgressCallback] = None,
) -> List[EpochMetric]:
    teacher_logits_all = _precompute_teacher_logits(teacher, train_x, device)

    optimizer = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    history: List[EpochMetric] = []
    histories["student_kd"] = history
    n_samples = train_x.size(0)

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        student.train()
        perm = torch.randperm(n_samples)
        running_loss = 0.0
        running_kd = 0.0
        running_ce = 0.0
        correct = 0

        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            images = train_x[idx].to(device)
            targets = train_y[idx].to(device)
            teacher_logits = teacher_logits_all[idx].to(device)

            optimizer.zero_grad()
            student_logits = student(images)

            soft_student = F.log_softmax(student_logits / temperature, dim=1)
            soft_teacher = F.softmax(teacher_logits / temperature, dim=1)
            kd_loss = F.kl_div(soft_student, soft_teacher, reduction="batchmean") * (
                temperature * temperature
            )
            ce_loss = F.cross_entropy(student_logits, targets)
            loss = alpha * kd_loss + (1.0 - alpha) * ce_loss

            loss.backward()
            optimizer.step()

            bs = images.size(0)
            running_loss += float(loss.item()) * bs
            running_kd += float(kd_loss.item()) * bs
            running_ce += float(ce_loss.item()) * bs
            correct += int((student_logits.argmax(dim=1) == targets).sum().item())

        scheduler.step()
        train_loss = running_loss / max(n_samples, 1)
        avg_kd = running_kd / max(n_samples, 1)
        avg_ce = running_ce / max(n_samples, 1)
        train_acc = (correct / max(n_samples, 1)) * 100.0
        val_loss, val_acc = _eval_epoch(student, val_x, val_y, device)
        elapsed = time.perf_counter() - t0

        metric = EpochMetric(
            epoch=epoch,
            train_loss=round(train_loss, 4),
            val_loss=round(val_loss, 4),
            train_acc=round(train_acc, 2),
            val_acc=round(val_acc, 2),
            kd_loss=round(avg_kd, 4),
            ce_loss=round(avg_ce, 4),
            elapsed_sec=round(elapsed, 2),
        )
        history.append(metric)

        if on_progress is not None:
            pct = progress_offset + (epoch / max(epochs, 1)) * progress_span
            on_progress(
                "student_kd",
                round(pct, 1),
                completed_global_epochs + epoch,
                total_global_epochs,
                f"Distilled Student (T={temperature:g}, alpha={alpha:g}) - Epoch {epoch}/{epochs} (Val Acc: {val_acc:.2f}%)",
                histories,
            )

    return history


class DistillationManager:
    """Manages MNIST datasets, Teacher/Student checkpoints, training runs, and evaluation state."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir
        self.data_dir = base_dir / "data"
        self.ckpt_dir = base_dir / "checkpoints"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.train_ds, self.test_ds = get_mnist_datasets(self.data_dir)
        self.train_x, self.train_y = _ds_to_tensors(self.train_ds)
        self.test_x, self.test_y = _ds_to_tensors(self.test_ds)
        self.test_loader = DataLoader(
            TensorDataset(self.test_x, self.test_y), batch_size=512, shuffle=False
        )

        self.teacher: Optional[TeacherNet] = None
        self.student_kd: Optional[StudentNet] = None
        self.student_baseline: Optional[StudentNet] = None
        self.state: Optional[DashboardState] = None

        self._load_persisted_state()

    @property
    def state_path(self) -> Path:
        return self.ckpt_dir / "state.json"

    def _load_persisted_state(self) -> None:
        teacher_path = self.ckpt_dir / "teacher.pt"
        kd_path = self.ckpt_dir / "student_kd.pt"
        base_path = self.ckpt_dir / "student_baseline.pt"

        if not (self.state_path.exists() and teacher_path.exists() and kd_path.exists() and base_path.exists()):
            return

        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
            state = DashboardState(**raw)
            variant: StudentVariant = str(state.config.get("student_variant", "compact"))  # type: ignore[assignment]

            teacher = TeacherNet().to(self.device)
            teacher.load_state_dict(torch.load(teacher_path, map_location=self.device, weights_only=True))
            teacher.eval()

            student_kd = StudentNet(variant=variant).to(self.device)
            student_kd.load_state_dict(torch.load(kd_path, map_location=self.device, weights_only=True))
            student_kd.eval()

            student_base = StudentNet(variant=variant).to(self.device)
            student_base.load_state_dict(torch.load(base_path, map_location=self.device, weights_only=True))
            student_base.eval()

            self.teacher = teacher
            self.student_kd = student_kd
            self.student_baseline = student_base
            self.state = state
        except Exception:
            self.teacher = None
            self.student_kd = None
            self.student_baseline = None
            self.state = None

    def get_dashboard_state(self) -> DashboardState:
        if self.state is not None:
            return self.state

        t = TeacherNet()
        s = StudentNet(variant="compact")
        return DashboardState(
            has_trained_models=False,
            active_run_id=None,
            config={
                "teacher_epochs": 4,
                "student_epochs": 6,
                "temperature": 4.0,
                "alpha": 0.7,
                "learning_rate": 0.001,
                "batch_size": 128,
                "student_variant": "compact",
                "train_subset": 20000,
            },
            complexities={
                "teacher": profile_model_complexity(t, "teacher", "Teacher CNN"),
                "student_kd": profile_model_complexity(s, "student_kd", "Student (Distilled)"),
                "student_baseline": profile_model_complexity(s, "student_baseline", "Student (Baseline)"),
            },
            histories={},
            evaluations={},
            agreement=None,
            experiments=[],
        )

    def get_models_map(self) -> Dict[str, Tuple[nn.Module, str]]:
        if self.teacher is None or self.student_kd is None or self.student_baseline is None:
            raise RuntimeError("Models have not been trained yet. Run a training experiment first.")
        return {
            "teacher": (self.teacher, "Teacher CNN"),
            "student_kd": (self.student_kd, "Student (Distilled)"),
            "student_baseline": (self.student_baseline, "Student (Baseline)"),
        }

    def run_experiment(
        self,
        req: TrainRequest,
        on_progress: Optional[ProgressCallback] = None,
    ) -> DashboardState:
        torch.manual_seed(42)
        np.random.seed(42)

        if req.train_subset < self.train_x.size(0):
            indices = torch.randperm(self.train_x.size(0))[: req.train_subset]
            sub_x = self.train_x[indices]
            sub_y = self.train_y[indices]
        else:
            sub_x = self.train_x
            sub_y = self.train_y

        existing_teacher_history: List[EpochMetric] = []
        if self.state is not None and "teacher" in self.state.histories:
            existing_teacher_history = self.state.histories["teacher"]

        need_teacher = req.retrain_teacher or self.teacher is None or not existing_teacher_history

        histories: Dict[str, List[EpochMetric]] = {}
        if not need_teacher and existing_teacher_history:
            histories["teacher"] = existing_teacher_history

        total_global_epochs = (req.teacher_epochs if need_teacher else 0) + (2 * req.student_epochs)
        completed_epochs = 0

        if need_teacher:
            teacher = TeacherNet().to(self.device)
            teacher_span = (req.teacher_epochs / max(total_global_epochs, 1)) * 90.0
            train_standard_model(
                model=teacher,
                train_x=sub_x,
                train_y=sub_y,
                val_x=self.test_x,
                val_y=self.test_y,
                epochs=req.teacher_epochs,
                batch_size=req.batch_size,
                lr=req.learning_rate,
                device=self.device,
                role_label="Teacher CNN",
                histories=histories,
                history_key="teacher",
                progress_offset=0.0,
                progress_span=teacher_span,
                total_global_epochs=total_global_epochs,
                completed_global_epochs=0,
                on_progress=on_progress,
            )
            completed_epochs += req.teacher_epochs
        else:
            assert self.teacher is not None
            teacher = self.teacher
            teacher_span = 0.0

        # Initialize Student Baseline and Distilled Student with identical starting weights
        torch.manual_seed(123)
        student_base = StudentNet(variant=req.student_variant).to(self.device)
        student_kd = copy.deepcopy(student_base).to(self.device)

        student_span = (req.student_epochs / max(total_global_epochs, 1)) * 90.0

        # Train Baseline Student (Cross-Entropy only, no distillation)
        train_standard_model(
            model=student_base,
            train_x=sub_x,
            train_y=sub_y,
            val_x=self.test_x,
            val_y=self.test_y,
            epochs=req.student_epochs,
            batch_size=req.batch_size,
            lr=req.learning_rate,
            device=self.device,
            role_label="Student Baseline (No KD)",
            histories=histories,
            history_key="student_baseline",
            progress_offset=teacher_span,
            progress_span=student_span,
            total_global_epochs=total_global_epochs,
            completed_global_epochs=completed_epochs,
            on_progress=on_progress,
        )
        completed_epochs += req.student_epochs

        # Train Distilled Student (KL Soft Targets + Cross-Entropy)
        train_distilled_student(
            student=student_kd,
            teacher=teacher,
            train_x=sub_x,
            train_y=sub_y,
            val_x=self.test_x,
            val_y=self.test_y,
            epochs=req.student_epochs,
            batch_size=req.batch_size,
            lr=req.learning_rate,
            temperature=req.temperature,
            alpha=req.alpha,
            device=self.device,
            histories=histories,
            progress_offset=teacher_span + student_span,
            progress_span=student_span,
            total_global_epochs=total_global_epochs,
            completed_global_epochs=completed_epochs,
            on_progress=on_progress,
        )

        if on_progress is not None:
            on_progress(
                "evaluating",
                94.0,
                total_global_epochs,
                total_global_epochs,
                "Benchmarking complexity, confusion matrices & per-class metrics...",
                histories,
            )

        teacher_comp = profile_model_complexity(teacher, "teacher", "Teacher CNN")
        kd_comp = profile_model_complexity(student_kd, "student_kd", "Student (Distilled)")
        base_comp = profile_model_complexity(student_base, "student_baseline", "Student (Baseline)")

        teacher_eval, t_preds, targets = evaluate_model(
            teacher, self.test_loader, "teacher", "Teacher CNN", self.device
        )
        kd_eval, kd_preds, _ = evaluate_model(
            student_kd, self.test_loader, "student_kd", "Student (Distilled)", self.device
        )
        base_eval, base_preds, _ = evaluate_model(
            student_base, self.test_loader, "student_baseline", "Student (Baseline)", self.device
        )
        agreement = compute_agreement_stats(t_preds, kd_preds, base_preds, targets)

        run_id = uuid.uuid4().hex[:8]
        previous_experiments = self.state.experiments if self.state is not None else []
        summary = ExperimentSummary(
            run_id=run_id,
            created_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            student_variant=req.student_variant,
            temperature=req.temperature,
            alpha=req.alpha,
            teacher_epochs=len(histories["teacher"]),
            student_epochs=req.student_epochs,
            train_subset=req.train_subset,
            teacher_acc=teacher_eval.test_accuracy,
            student_kd_acc=kd_eval.test_accuracy,
            student_baseline_acc=base_eval.test_accuracy,
            kd_gain=round(kd_eval.test_accuracy - base_eval.test_accuracy, 2),
            param_compression_ratio=round(teacher_comp.total_params / max(kd_comp.total_params, 1), 2),
            flops_reduction_ratio=round(teacher_comp.flops / max(kd_comp.flops, 1), 2),
            speedup_ratio=round(
                teacher_comp.single_inference_ms / max(kd_comp.single_inference_ms, 1e-4), 2
            ),
        )
        experiments = [summary, *previous_experiments][:15]

        new_state = DashboardState(
            has_trained_models=True,
            active_run_id=run_id,
            config=req.model_dump(),
            complexities={
                "teacher": teacher_comp,
                "student_kd": kd_comp,
                "student_baseline": base_comp,
            },
            histories=histories,
            evaluations={
                "teacher": teacher_eval,
                "student_kd": kd_eval,
                "student_baseline": base_eval,
            },
            agreement=agreement,
            experiments=experiments,
        )

        torch.save(teacher.state_dict(), self.ckpt_dir / "teacher.pt")
        torch.save(student_kd.state_dict(), self.ckpt_dir / "student_kd.pt")
        torch.save(student_base.state_dict(), self.ckpt_dir / "student_baseline.pt")
        self.state_path.write_text(new_state.model_dump_json(indent=2), encoding="utf-8")

        self.teacher = teacher
        self.student_kd = student_kd
        self.student_baseline = student_base
        self.state = new_state

        return new_state
