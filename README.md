SPAR-Net

Star-Preserving Astronomical Restoration Network A Residual U-Net approach to low-light astrophotography

Team Castor & Pollux (Namrata Murjani, Rohitashwa Pandey) · Cosmothon 2026, Problem 03 (AI/ML)

Status: early prototype. Trained on a small synthetic dataset and not yet validated on real telescope data.

What it does

SPAR-Net aims to reveal faint structure in low-light night-sky images while keeping stars intact. A Residual U-Net predicts a correction that is added to the input:

output = clamp(input + predicted_residual, 0, 1)

What's in this repo
Residual U-Net prototype: ResidualUNet(base=24), channels 3→24→48→96→192, L1 loss, AdamW, 256×256 patches, trained on 100 synthetic pairs (CPU-only laptop).
Streamlit demo: loads FITS/PNG/JPG, applies percentile normalization + Asinh stretch, exports PNG/FITS. This is display enhancement only and is not connected to the neural model.
Results
Test	Result
Synthetic validation (epoch 11)	PSNR 33.09 dB, L1 0.0127
Real M13 image	Output nearly black (synthetic-to-real gap)

33.09 dB is a synthetic result, not real-telescope performance.

Run the demo
bash
pip install -r requirements.txt
streamlit run app.py   # change to your file name
Next steps

Train on realistic, varied degradations and real night-sky data, then check star positions, brightness and artefacts to confirm the model does not invent detail.
