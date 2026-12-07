from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.main import app
from backend.models import StudentNet, TeacherNet, profile_model_complexity


def test_model_complexity_ordering() -> None:
    teacher = profile_model_complexity(TeacherNet(), "teacher", "Teacher CNN")
    compact = profile_model_complexity(StudentNet("compact"), "student_kd", "Student Compact")
    micro = profile_model_complexity(StudentNet("micro"), "student_kd", "Student Micro")

    assert teacher.total_params > compact.total_params > micro.total_params
    assert teacher.flops > compact.flops > micro.flops
    assert len(teacher.layers) > len(compact.layers)


def test_api_health_and_dashboard() -> None:
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["test_samples"] == 10000

        dash = client.get("/api/dashboard")
        assert dash.status_code == 200
        d_json = dash.json()
        assert "complexities" in d_json
        assert "teacher" in d_json["complexities"]
        assert "student_kd" in d_json["complexities"]


def test_complexity_preview_endpoint() -> None:
    with TestClient(app) as client:
        for variant in ("micro", "compact", "standard"):
            resp = client.get(f"/api/complexity-preview?variant={variant}")
            assert resp.status_code == 200
            data = resp.json()
            assert data["param_compression_ratio"] > 5.0
            assert data["flops_reduction_ratio"] > 5.0


def test_samples_and_prediction_if_trained() -> None:
    with TestClient(app) as client:
        samples_resp = client.get("/api/samples?limit=10")
        assert samples_resp.status_code == 200
        samples = samples_resp.json()["samples"]
        assert len(samples) == 10

        dash = client.get("/api/dashboard").json()
        if dash["has_trained_models"]:
            pred_resp = client.post(
                "/api/predict/sample",
                json={"sample_index": samples[0]["sample_index"], "temperature": 4.0},
            )
            assert pred_resp.status_code == 200
            pred = pred_resp.json()
            assert set(pred["predictions"].keys()) == {"teacher", "student_kd", "student_baseline"}
            assert len(pred["predictions"]["teacher"]["probabilities"]) == 10
            assert len(pred["predictions"]["student_kd"]["soft_probabilities"]) == 10

            pix_resp = client.post(
                "/api/predict/pixels",
                json={"pixels": samples[0]["pixels"], "temperature": 4.0},
            )
            assert pix_resp.status_code == 200


def test_report_download_endpoint() -> None:
    with TestClient(app) as client:
        resp_rtf = client.get("/api/report/download?format=rtf")
        assert resp_rtf.status_code == 200
        assert resp_rtf.text.startswith("{\\rtf1")
        assert "\\pngblip" in resp_rtf.text

        resp_md = client.get("/api/report/download?format=md")
        assert resp_md.status_code == 200
        assert "MIT Vishwaprayag University" in resp_md.text
