from __future__ import annotations

import time
from typing import Dict, List, Tuple

import torch
import torch.nn as nn

from .schemas import LayerProfile, ModelComplexity, ModelRole, StudentVariant


class TeacherNet(nn.Module):
    """High-capacity Convolutional Neural Network serving as the Teacher on MNIST."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu1 = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.relu2 = nn.ReLU(inplace=True)
        self.pool1 = nn.MaxPool2d(2)
        self.drop1 = nn.Dropout2d(0.15)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.relu3 = nn.ReLU(inplace=True)

        self.conv4 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(128)
        self.relu4 = nn.ReLU(inplace=True)
        self.pool2 = nn.MaxPool2d(2)
        self.drop2 = nn.Dropout2d(0.20)

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(128 * 7 * 7, 128)
        self.bn5 = nn.BatchNorm1d(128)
        self.relu5 = nn.ReLU(inplace=True)
        self.drop3 = nn.Dropout(0.25)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu1(self.bn1(self.conv1(x)))
        x = self.drop1(self.pool1(self.relu2(self.bn2(self.conv2(x)))))
        x = self.relu3(self.bn3(self.conv3(x)))
        x = self.drop2(self.pool2(self.relu4(self.bn4(self.conv4(x)))))
        x = self.flatten(x)
        x = self.drop3(self.relu5(self.bn5(self.fc1(x))))
        return self.fc2(x)


class StudentNet(nn.Module):
    """Lightweight Convolutional Neural Network serving as the Student on MNIST."""

    VARIANT_CONFIG: Dict[StudentVariant, Tuple[int, int, int, bool]] = {
        # (c1, c2, hidden_dim, use_adaptive_pool_4x4)
        "micro": (4, 8, 24, True),
        "compact": (8, 16, 22, False),
        "standard": (12, 24, 32, False),
    }

    def __init__(self, variant: StudentVariant = "compact") -> None:
        super().__init__()
        if variant not in self.VARIANT_CONFIG:
            raise ValueError(f"Unsupported student variant: {variant}")
        self.variant = variant
        c1, c2, hidden, adaptive = self.VARIANT_CONFIG[variant]

        self.conv1 = nn.Conv2d(1, c1, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU(inplace=True)
        self.pool1 = nn.MaxPool2d(2)

        self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU(inplace=True)
        self.pool2 = nn.MaxPool2d(2)

        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4)) if adaptive else nn.Identity()
        spatial = 4 if adaptive else 7

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(c2 * spatial * spatial, hidden)
        self.relu3 = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(hidden, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.adaptive_pool(x)
        x = self.flatten(x)
        x = self.relu3(self.fc1(x))
        return self.fc2(x)


def describe_architecture(model: nn.Module) -> str:
    if isinstance(model, TeacherNet):
        return "4-Layer Deep CNN (32→64→128→128 + BN + Dropout + FC128)"
    if isinstance(model, StudentNet):
        c1, c2, hidden, adaptive = StudentNet.VARIANT_CONFIG[model.variant]
        pool_tag = "GAP4×4" if adaptive else "7×7"
        return f"Tiny 2-Conv CNN ({c1}→{c2} + {pool_tag} + FC{hidden})"
    return model.__class__.__name__


def count_model_size_kb(model: nn.Module) -> float:
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    return round((param_bytes + buffer_bytes) / 1024.0, 2)


def profile_layers_and_macs(model: nn.Module) -> Tuple[List[LayerProfile], int, int]:
    """Compute per-layer output shape, parameters, MACs, and FLOPs for a 1x28x28 input."""
    model.eval()
    profiles: List[LayerProfile] = []
    hooks = []
    total_macs = 0

    def make_hook(name: str, module: nn.Module):
        def hook(_mod: nn.Module, inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
            nonlocal total_macs
            if not isinstance(out, torch.Tensor):
                return
            out_shape = "×".join(str(d) for d in out.shape[1:])
            params = sum(p.numel() for p in module.parameters(recurse=False))
            macs = 0

            if isinstance(module, nn.Conv2d):
                # MACs = out_h * out_w * out_c * (in_c / groups * k_h * k_w)
                _, out_c, out_h, out_w = out.shape
                k_h, k_w = module.kernel_size
                in_c_per_group = module.in_channels // module.groups
                macs = out_h * out_w * out_c * (in_c_per_group * k_h * k_w)
                if module.bias is not None:
                    macs += out_h * out_w * out_c
            elif isinstance(module, nn.Linear):
                macs = module.in_features * module.out_features
                if module.bias is not None:
                    macs += module.out_features
            elif isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
                macs = 2 * out[0].numel()
            elif isinstance(module, (nn.ReLU, nn.MaxPool2d, nn.AdaptiveAvgPool2d)):
                macs = inp[0][0].numel() if isinstance(inp[0], torch.Tensor) else out[0].numel()

            flops = 2 * macs if isinstance(module, (nn.Conv2d, nn.Linear)) else macs
            total_macs += macs
            profiles.append(
                LayerProfile(
                    name=name,
                    layer_type=module.__class__.__name__,
                    output_shape=out_shape,
                    params=params,
                    flops=flops,
                )
            )

        return hook

    for name, mod in model.named_modules():
        if len(list(mod.children())) > 0:
            continue
        if isinstance(mod, (nn.Dropout, nn.Dropout2d, nn.Identity)):
            continue
        hooks.append(mod.register_forward_hook(make_hook(name, mod)))

    dummy = torch.zeros(1, 1, 28, 28)
    with torch.no_grad():
        model(dummy)

    for h in hooks:
        h.remove()

    total_flops = sum(layer.flops for layer in profiles)
    return profiles, total_macs, total_flops


def benchmark_latency(model: nn.Module, single_runs: int = 80, batch_runs: int = 20) -> Tuple[float, float]:
    """Measure CPU single-image latency (ms) and batch-64 throughput (images/sec)."""
    model.eval()
    x_single = torch.randn(1, 1, 28, 28)
    x_batch = torch.randn(64, 1, 28, 28)

    with torch.no_grad():
        for _ in range(10):
            model(x_single)
        t0 = time.perf_counter()
        for _ in range(single_runs):
            model(x_single)
        t1 = time.perf_counter()

        for _ in range(5):
            model(x_batch)
        t2 = time.perf_counter()
        for _ in range(batch_runs):
            model(x_batch)
        t3 = time.perf_counter()

    single_ms = ((t1 - t0) / single_runs) * 1000.0
    batch_ips = (64 * batch_runs) / max(t3 - t2, 1e-6)
    return round(single_ms, 4), round(batch_ips, 1)


def profile_model_complexity(model: nn.Module, role: ModelRole, label: str) -> ModelComplexity:
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    size_kb = count_model_size_kb(model)
    layers, macs, flops = profile_layers_and_macs(model)
    single_ms, batch_ips = benchmark_latency(model)

    return ModelComplexity(
        role=role,
        label=label,
        architecture=describe_architecture(model),
        total_params=total_params,
        trainable_params=trainable_params,
        size_kb=size_kb,
        flops=flops,
        macs=macs,
        single_inference_ms=single_ms,
        batch_throughput_ips=batch_ips,
        layers=layers,
    )
