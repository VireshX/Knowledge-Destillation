# MNIST Knowledge Distillation Studio
## Project Report

**Institution:** MIT Vishwaprayag University  
**Project:** MNIST Knowledge Distillation Studio  
**Repository:** https://github.com/VireshX/Knowledge-Destillation

---

## 1. Abstract

MNIST Knowledge Distillation Studio is an interactive application for exploring knowledge distillation in image classification. It uses a high-capacity Teacher Convolutional Neural Network (CNN) to guide smaller Student CNN models on the MNIST handwritten-digit dataset. The application provides a dashboard for training, comparing model complexity, inspecting predictions, and exploring the effect of soft targets.

## 2. Objectives

- Demonstrate knowledge distillation from a teacher model to smaller student models.
- Compare a distilled student with a baseline student trained using standard cross-entropy.
- Visualize training behaviour, model complexity, and prediction results.
- Provide an interactive interface for experimenting with distillation settings.

## 3. Technology Stack

| Component | Technology |
|---|---|
| Backend API | Python, FastAPI |
| Deep learning | PyTorch |
| Numerical processing | NumPy |
| Frontend | ReactJS, Vite |
| Dataset | MNIST |
| API testing | pytest, FastAPI TestClient |
| Containerization | Docker, Docker Compose |
| CI/CD | GitHub Actions |

## 4. System Overview

The application has a React frontend and a FastAPI backend. The frontend communicates with backend API endpoints to retrieve dashboard information, configure and start training, inspect training status, load MNIST samples, request predictions, and download a project report.

The backend manages the teacher and student models, training workflow, evaluation, model-complexity profiling, and prediction responses.

## 5. Knowledge Distillation Approach

The project compares three models:

1. **Teacher CNN:** A deeper convolutional network used as the teacher.
2. **Student (Distilled):** A smaller student model trained using teacher soft targets and ground-truth labels.
3. **Student (Baseline):** A comparable student model trained using standard cross-entropy without distillation.

The distillation objective combines a softened teacher–student distribution loss with the ordinary label-based classification loss. The temperature parameter controls the softness of the probability distributions, while the distillation weight balances the two loss terms.

The application supports student capacity variants named `micro`, `compact`, and `standard`.

## 6. Features

- Configure temperature, distillation weight, student capacity, epochs, learning rate, and training subset.
- View training and validation accuracy and loss curves.
- Compare accuracy against parameter complexity.
- Inspect parameter count, FLOPs/MACs, weight memory footprint, inference latency, and throughput.
- Explore per-class accuracy and confusion matrices.
- Compare teacher and student predictions.
- Draw a digit in the browser and inspect predictions.
- Load example MNIST test digits.
- View experiment run history.

## 7. API Overview

The backend exposes API routes for health status, dashboard data, model-complexity previews, training, training status, MNIST samples, predictions, and report downloads. The automated API tests exercise health/dashboard responses, complexity previews, samples/predictions, and report-download behaviour.

## 8. Running the Application

### Backend

```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Open the Vite development URL shown in the terminal (typically `http://localhost:5173`).

## 9. Docker Deployment

The project has separate Docker build definitions for the backend and frontend, orchestrated using Docker Compose. The backend serves the FastAPI application on port 8000. The frontend production build is served by Nginx and exposed on host port 3000. Nginx forwards `/api/` requests to the Compose backend service.

Typical commands from the project root:

```bash
docker compose build
docker compose up -d
docker compose ps
docker compose logs
docker compose down
```

## 10. Testing and Continuous Integration

The backend test suite is run with pytest. The frontend production bundle is checked with the Vite build command. A GitHub Actions workflow is configured to run backend tests, build the frontend, build Docker images, and publish images to GitHub Container Registry on the configured main-branch/tag trigger after successful prerequisite jobs.

The report-download endpoint tests expect the Markdown and RTF report files to be present in the repository root. These files are included with this report.

## 11. Conclusion

The project provides a practical, interactive demonstration of knowledge distillation on MNIST. By comparing a teacher, a distilled student, and a baseline student, it helps users examine the relationship between predictive behaviour and model efficiency. The dashboard, API, Docker setup, automated tests, and GitHub Actions workflow support experimentation and reproducible development.

## 12. References

- Hinton, G., Vinyals, O., and Dean, J. *Distilling the Knowledge in a Neural Network*.
- MNIST handwritten digit database.
- FastAPI documentation: https://fastapi.tiangolo.com/
- PyTorch documentation: https://pytorch.org/docs/
- React documentation: https://react.dev/
- GitHub Actions documentation: https://docs.github.com/actions
