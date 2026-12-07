# MNIST Knowledge Distillation Studio

An interactive **Knowledge Distillation** dashboard built with **FastAPI**, **PyTorch**, and **ReactJS (Vite)** that transfers knowledge from a high-capacity **Teacher CNN** to a compact **Student CNN** on the **MNIST** handwritten digit dataset, comparing accuracy, model complexity, and prediction behavior through live visualizations.

## Key Capabilities

1. **Interactive Distillation Lab**
   - Configure **Temperature ($T$)**, **Distillation Weight ($\alpha$)**, **Student Capacity** (`micro`, `compact`, `standard`), **Epochs**, **Learning Rate**, and **Training Subset**.
   - Trains three models for rigorous comparison:
     - **Teacher CNN**: 4-layer deep convolutional network with BatchNorm & Dropout (~1.05M parameters).
     - **Student (Distilled)**: Lightweight 2-conv network (~3.7K–40.7K parameters) trained using Hinton's Knowledge Distillation loss:
       $$\mathcal{L}_{KD} = \alpha T^2 \, \mathrm{KL}\big(\sigma(z_s/T) \,\|\, \sigma(z_t/T)\big) + (1 - \alpha)\,\mathrm{CE}(z_s, y)$$
     - **Student (Baseline)**: Identical lightweight architecture trained from the same initial weights using standard Cross-Entropy only.

2. **Visualizations & Analytics**
   - **Training & Trade-offs**: Epoch-by-epoch Validation/Training Accuracy & Loss curves (with KD soft-target loss overlay), Accuracy vs. Parameter Complexity Pareto scatter plot, and Experiment Run History table.
   - **Model Complexity**: Parameter count, FLOPs / MACs per image, weight memory footprint (KB), CPU inference latency (ms), throughput (img/s), and layer-by-layer structural breakdown.
   - **Prediction & Soft Targets**: Per-class accuracy across digits `0–9`, interactive `10×10` Confusion Matrices, Teacher-Student agreement & "KD Rescued" statistics, and an interactive **Temperature ($T$) Soft Targets Explorer**.
   - **Live Digit Playground**: Interactive `280×280` drawing canvas with MNIST bounding-box + center-of-mass normalization, `28×28` tensor preview, quick-load MNIST test digits, and side-by-side real-time predictions.

## Running Locally

### 1. Start the FastAPI Backend
```powershell
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

### 2. Start the ReactJS Frontend
```powershell
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173` in your browser.
