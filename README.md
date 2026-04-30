# ForensicAI - PyTorch Deepfake Detection, Attribution, and Prompt Reconstruction

This repository now uses PyTorch end to end for three image forensics tasks:

- Binary detection: `real` vs `fake`
- Attribution: manipulation family classification
- Prompt reconstruction: embedding-based prompt label inference

## Project layout

```text
deepfake/
|- app/
|  |- streamlit_app.py
|- models/
|  |- efficientnet.py
|  |- ensemble.py
|  |- vit.py
|- training/
|  |- train_detection.py
|  |- train_attribution.py
|  |- train_prompt.py
|- utils/
|  |- metrics.py
|  |- preprocessing.py
|  |- torch_training.py
|- outputs/
|  |- models/
|  |- reports/
|  |- plots/
```

## PyTorch checkpoints

Training now writes `.pt` checkpoints:

- `outputs/models/detection.pt`
- `outputs/models/attribution.pt`
- `outputs/models/prompt.pt`

Each checkpoint includes the model weights plus metadata such as `task`, `class_names`, `image_size`, and `embedding_dim` when needed. The Streamlit app reads that metadata directly.

## Train

Install dependencies:

```bash
pip install -r requirements.txt
```

If you have an old TensorFlow virtual environment in the repo, remove it first so the global interpreter or a fresh PyTorch-only environment is used:

```powershell
Remove-Item -Recurse -Force .\venv
```

Run the three training pipelines:

```bash
python training/train_detection.py
python training/train_attribution.py
python training/train_prompt.py
```

## Run the app

```bash
streamlit run app/streamlit_app.py
```

## Notes

- Detection and attribution use an EfficientNet-B0 classifier head in PyTorch.
- Prompt reconstruction uses an EfficientNet-B0 encoder with normalized embedding output.
- The training scripts keep writing evaluation text reports and plots to `outputs/reports` and `outputs/plots`.
# Deepfake-Detection
