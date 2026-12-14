
import os
import glob
import time

import torch
import numpy as np
import matplotlib.pyplot as plt

from astropy.io import fits
from astra_model import ResidualUNet


# ============================================================
# 1. CONFIGURATION
# ============================================================

DEVICE = torch.device("cpu")

CHECKPOINT_PATH = "checkpoints/astra_resunet_backup.pt"
FITS_PATTERN = "fits_sample/M13/*.fits"

TILE_SIZE = 256

OUTPUT_PNG = "M13_ASTRA_Comparison.png"
OUTPUT_FITS = "M13_ASTRA_model_output_normalized.fits"
OUTPUT_NPY = "M13_ASTRA_model_output.npy"


# ============================================================
# 2. LOAD TRAINED MODEL
# ============================================================

print("\nLoading ASTRA model...")

if not os.path.exists(CHECKPOINT_PATH):
    raise FileNotFoundError(CHECKPOINT_PATH)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

model = ResidualUNet(base=checkpoint["base"])

model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True
)

model.to(DEVICE)
model.eval()

print("Model loaded successfully")
print("Architecture: Residual U-Net")
print("Base channels:", checkpoint["base"])
print("Training epoch:", checkpoint.get("epoch", "Unknown"))


# ============================================================
# 3. LOAD ORIGINAL FITS IMAGE
# ============================================================

print("\nLoading M13 observation...")

fits_files = sorted(glob.glob(FITS_PATTERN))

if not fits_files:
    raise FileNotFoundError(
        f"No FITS images found matching {FITS_PATTERN}"
    )

fits_path = fits_files[0]

with fits.open(fits_path) as hdul:
    original = hdul[0].data.astype(np.float32)
    original_header = hdul[0].header.copy()

if original.ndim != 2:
    raise ValueError(
        f"Expected a 2D FITS image, received {original.shape}"
    )

if not np.isfinite(original).all():
    raise ValueError(
        "Input contains NaN or infinite values. "
        "Handle invalid pixels before inference."
    )

print("Selected:", fits_path)
print("Image dimensions:", original.shape)
print("Original min/max:", original.min(), original.max())


# ============================================================
# 4. NORMALIZE INPUT
# ============================================================

print("\nNormalizing image...")

lo, hi = np.percentile(original, [1, 99.8])

if hi <= lo:
    raise ValueError("Invalid normalization range.")

normalized = np.clip(
    (original - lo) / (hi - lo),
    0.0,
    1.0
).astype(np.float32)

print("Normalization range:", lo, hi)
print("Normalized mean:", normalized.mean())


# ============================================================
# 5. PAD IMAGE TO COMPLETE TILES
# ============================================================

height, width = normalized.shape

pad_h = (TILE_SIZE - height % TILE_SIZE) % TILE_SIZE
pad_w = (TILE_SIZE - width % TILE_SIZE) % TILE_SIZE

padded = np.pad(
    normalized,
    ((0, pad_h), (0, pad_w)),
    mode="reflect"
)

padded_h, padded_w = padded.shape

print("\nOriginal dimensions:", height, width)
print("Padded dimensions:", padded_h, padded_w)
print("Padding:", pad_h, pad_w)


# ============================================================
# 6. RUN MODEL INFERENCE
# ============================================================

print("\nRunning ASTRA inference on CPU...")

output = np.zeros(
    (padded_h, padded_w),
    dtype=np.float32
)

start_time = time.perf_counter()

with torch.inference_mode():

    for y in range(0, padded_h, TILE_SIZE):

        for x in range(0, padded_w, TILE_SIZE):

            patch = padded[
                y:y + TILE_SIZE,
                x:x + TILE_SIZE
            ]

            # Convert grayscale to three channels
            rgb_patch = np.repeat(
                patch[None, :, :],
                3,
                axis=0
            )

            tensor = torch.from_numpy(
                rgb_patch
            ).unsqueeze(0).float().to(DEVICE)

            restored = model(tensor)

            # Convert RGB prediction back to grayscale
            restored_gray = (
                restored[0]
                .mean(dim=0)
                .cpu()
                .numpy()
            )

            output[
                y:y + TILE_SIZE,
                x:x + TILE_SIZE
            ] = restored_gray

            print(
                f"\rProcessed tile: "
                f"{y // TILE_SIZE + 1}/"
                f"{padded_h // TILE_SIZE}, "
                f"column {x // TILE_SIZE + 1}/"
                f"{padded_w // TILE_SIZE}",
                end=""
            )

elapsed = time.perf_counter() - start_time

# Remove padding
output = output[:height, :width]

print("\n\nInference completed.")
print("Processing time:", round(elapsed, 2), "seconds")


# ============================================================
# 7. OUTPUT DIAGNOSTICS
# ============================================================

print("\n========== ASTRA DIAGNOSTICS ==========")

print(
    "Input min/max/mean/std:",
    float(normalized.min()),
    float(normalized.max()),
    float(normalized.mean()),
    float(normalized.std())
)

print(
    "Output min/max/mean/std:",
    float(output.min()),
    float(output.max()),
    float(output.mean()),
    float(output.std())
)

print(
    "Output percentiles:",
    np.percentile(
        output,
        [1, 10, 25, 50, 75, 90, 99, 99.8]
    )
)

print("NaN detected:", np.isnan(output).any())
print("Inf detected:", np.isinf(output).any())

print("=======================================")


# ============================================================
# 8. DISPLAY STRETCH
# ============================================================

def display_stretch(image):

    image = np.asarray(image, dtype=np.float32)

    low, high = np.percentile(
        image,
        [1, 99.8]
    )

    if high <= low:
        return np.zeros_like(image)

    stretched = np.clip(
        (image - low) / (high - low),
        0,
        1
    )

    return stretched


original_display = display_stretch(normalized)

output_display = display_stretch(output)


# ============================================================
# 9. SAVE MODEL OUTPUT
# ============================================================

# Save numerical output separately.
np.save(OUTPUT_NPY, output)

# Save normalized model output as a new FITS file.
output_header = original_header.copy()

output_header["HISTORY"] = (
    "ASTRA Residual U-Net inference; "
    "normalized model output, not calibrated physical data."
)

fits.PrimaryHDU(
    data=output.astype(np.float32),
    header=output_header
).writeto(
    OUTPUT_FITS,
    overwrite=True
)


# ============================================================
# 10. GENERATE COMPARISON IMAGE
# ============================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(15, 8)
)

axes[0].imshow(
    original_display,
    cmap="gray",
    vmin=0,
    vmax=1
)

axes[0].set_title(
    "Original M13 observation",
    fontsize=13
)

axes[0].axis("off")


axes[1].imshow(
    output_display,
    cmap="gray",
    vmin=0,
    vmax=1
)

axes[1].set_title(
    "ASTRA model output\n"
    "(independently stretched for diagnosis)",
    fontsize=12
)

axes[1].axis("off")


fig.suptitle(
    "ASTRA — Real Astronomical Image Inference",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    OUTPUT_PNG,
    dpi=180,
    bbox_inches="tight"
)

plt.close()

print("\n========== FILES GENERATED ==========")
print(OUTPUT_PNG)
print(OUTPUT_FITS)
print(OUTPUT_NPY)
print("=====================================")

print("\nASTRA inference pipeline finished.")
