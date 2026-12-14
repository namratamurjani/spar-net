ASTRA Neural Model Starter
==========================

This is a first supervised ML baseline, NOT a validated astrophotography model.
The generator creates artificial star fields and paired noisy/clean images so
the pipeline can be tested while the promised Cosmino dataset is unavailable.
Do not describe synthetic results as real-dataset validation.

Run these commands in the ASTRA VS Code terminal (with its .venv activated):

  python -m pip install -r requirements-model.txt

For NVIDIA GPU training, install the CUDA-enabled PyTorch build appropriate
for the machine/driver using the official PyTorch install selector.

  python generate_synthetic_dataset.py --train 1200 --val 150 --size 256
  python train_astra.py --epochs 12 --batch-size 8

Checkpoint: checkpoints/astra_resunet.pt

If CUDA runs out of memory, try --batch-size 4. For a quick pipeline test,
use --train 400 --val 60. On CPU, use a smaller dataset and expect slower runs.

Model: compact residual U-Net; supervised noisy-to-clean learning; L1 loss;
validation L1 and PSNR. infer_astra.py provides model loading and inference.

When the Cosmino dataset arrives, inspect its structure and labels first.
Create a separate real-data train/validation split and report those results
separately. Synthetic star fields cannot represent every real sensor, optic,
tracking, sky-gradient, nebula or galaxy condition.
