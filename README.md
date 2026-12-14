# SPAR-Net
**Star-Preserving Astronomical Restoration Network**  
*A Residual U-Net approach to low-light astrophotography*[cite: 1, 2]

---

## Overview
**SPAR-Net** (formerly *ASTRA*) is a research effort toward a generalized, star-preserving image-to-image restoration model for low-light astrophotography[cite: 1, 2]. Low-light astronomical observations span a massive dynamic range where bright point-like stars coexist with faint nebulae, galaxies, and diffuse emission[cite: 3]. SPAR-Net aims to learn a mapping from degraded low-light observations to cleaner, more interpretable images—improving the visibility of faint structures without creating, deleting, smearing, or distorting celestial features[cite: 2].

> **Project Status & Scope Note**  
> This repository separates three distinct components:
> 1. **Intended Generalized Model:** A future Residual U-Net restoration system trained and validated across diverse real and simulated astronomical scenes.
> 2. **Early Neural Prototype:** A preliminary Residual U-Net checkpoint trained on a small synthetic dataset (not yet validated for general real-telescope inference).
> 3. **Current Streamlit Demo:** A standalone classical **display-enhancement** tool (percentile normalization + Asinh stretch) used for visualization—neural inference is **not** connected to this UI[cite: 1, 2, 6, 7, 9, 11].

---

## Project Components

### 1. Generalized Restoration Direction (Target Architecture)
To generalize beyond single-target memorization, the generalized SPAR-Net model is designed around the following principles:
* **Scene & Sensor Diversity:** Robustness across varied object classes (star fields, nebulae, galaxies, clusters, deep-field scenes), star densities, background gradients, and exposure/sensor noise conditions.
* **Preservation Constraints:** Retaining star centroids, relative astrometric positions, point-spread function (PSF) profiles, and extended-object morphology while avoiding hallucinated structures.
* **Leakage-Free Data Splits:** Splitting training, validation, and test sets strictly by complete source object/observation rather than random image crops.
* **Modular Pipeline:** Separating scientific pixel processing (FITS/image input adapters, documented intensity scaling, model inference) from display-only visualization transforms[cite: 2, 3, 8, 9].

### 2. Early Neural Prototype (Proof-of-Concept)
An initial Residual U-Net prototype was implemented and trained to establish a baseline[cite: 5, 6]:
* **Architecture:** Residual U-Net (`base=24`) operating on 3-channel RGB inputs.
  * *Blocks:* Two $3\times3$ `Conv-BatchNorm-ReLU` layers with a $1\times1$ skip projection.
  * *Encoder / Bottleneck:* Channel progression $3 \rightarrow 24 \rightarrow 48 \rightarrow 96$, bottleneck at $192$ channels.
  * *Decoder & Output:* Transposed convolutions with encoder skip concatenations, outputting a residual prediction via `clamp(input + predicted_residual, 0, 1)`.
* **Training Configuration:**
  * **Dataset:** 100 synthetic paired PNGs (train) / 20 synthetic paired PNGs (validation) at $256\times256$ resolution.
  * **Optimization:** `AdamW` optimizer (learning rate exponent truncated in source specification), $L_1$ loss, batch size 8, trained for 12 epochs (best checkpoint at epoch 11) with random horizontal/vertical flips.
* **Benchmark & Limitations:**
  * **Synthetic Validation (Epoch 11):** `33.09 dB` PSNR | `0.0127` L1.
  * **Real-Data Test (M13):** Inference output was strongly suppressed/nearly black, highlighting a **synthetic-to-real domain gap** (likely tied to input scaling/normalization mismatches, synthetic noise assumptions, or residual clipping) that is the primary focus of ongoing research[cite: 5, 6, 7].

### 3. Current Streamlit Application (Classical Display Enhancement)
The current interactive interface provides classical visualization utilities independent of the neural checkpoint[cite: 9]:
* **Supported Formats:** 2D primary-HDU `.fits` files (with basic FITS header metadata extraction) as well as `.jpg` and `.png` images.
* **Processing Pipeline:** Percentile normalization followed by an **Asinh intensity stretch** for visual inspection.
* **Features:** Side-by-side comparison (normalized input vs. Asinh-stretched output) and export to `.png` or `.fits`[cite: 9].

---

## Evaluation Framework
To validate future generalized checkpoints beyond single scalar metrics, evaluation spans multiple dimensions:
* **Pixel Fidelity:** PSNR, SSIM, and MAE/L1 across per-scene distributions (not just dataset averages).
* **Noise Suppression:** Background-region variance and robust standard deviation before and after restoration.
* **Star Preservation:** Star detection precision/recall, centroid displacement, PSF width (FWHM) change, and photometry/flux error.
* **Morphology & Hallucination Audits:** Visual and structural checks on low-surface-brightness nebulae/galaxies to verify no false point sources, ringing, or over-smoothing are introduced[cite: 7].

---

## Getting Started

> *Note: Update the commands and paths below to match your local repository structure.*

### Prerequisites
* Python 3.9+
* PyTorch (for Residual U-Net training/inference)
* Streamlit, Astropy, NumPy, Pillow (for FITS handling and the display-enhancement UI)[cite: 6, 9]

### Running the Streamlit Display-Enhancement Demo
```bash
# Clone the repository
git clone [https://github.com/](https://github.com/)<your-username>/SPAR-Net.git
cd SPAR-Net

# Install dependencies
pip install -r requirements.txt

# Launch the classical Asinh visualization app
streamlit run app.py
