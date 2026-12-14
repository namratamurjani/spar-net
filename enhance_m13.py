
import glob
import time
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits

start = time.time()

# Load original M13
files = sorted(glob.glob("fits_sample/M13/*.fits"))
if not files:
    files = sorted(glob.glob("fits_sample/M13/*.fit"))

if not files:
    raise FileNotFoundError("M13 FITS not found")

with fits.open(files[0]) as hdul:
    data = hdul[0].data.astype(np.float32)

if data.ndim != 2:
    raise ValueError("Expected a 2D image")

# Robust display limits
vmin, vmax = np.percentile(data, [1, 99.8])
if vmax <= vmin:
    raise ValueError("Invalid intensity range")

# Normalize without modifying original data
normalized = np.clip((data - vmin) / (vmax - vmin), 0, 1)

# Three display stretches
linear = normalized
sqrt_stretch = np.sqrt(normalized)

a = 0.1
asinh_stretch = np.arcsinh(normalized / a)
asinh_stretch /= np.arcsinh(1 / a)

# Generate comparison
fig, axes = plt.subplots(1, 3, figsize=(16, 7))

images = [
    (linear, "Linear stretch"),
    (sqrt_stretch, "Square-root stretch"),
    (asinh_stretch, "Asinh stretch")
]

for ax, (img, title) in zip(axes, images):
    ax.imshow(img, cmap="gray", origin="lower", vmin=0, vmax=1)
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()
plt.savefig(
    "M13_Stretch_Comparison.png",
    dpi=160,
    bbox_inches="tight"
)
plt.close()

print("SUCCESS: M13_Stretch_Comparison.png")
print("Processing time:", round(time.time() - start, 2), "seconds")
