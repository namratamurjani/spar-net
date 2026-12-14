
import numpy as np
from PIL import Image
from infer_astra import load_astra_model, restore_image

print("Loading ASTRA...")

model, device = load_astra_model(
    "checkpoints/astra_resunet.pt"
)

print("Model loaded on:", device)

# Load original photograph
original = np.array(
    Image.open("test_image.jpg.jpeg").convert("RGB")
)

print("Original:", original.shape)
Image.fromarray(original).save("01_Original.png")

# Run ASTRA
print("Running restoration...")

raw = restore_image(original, model, device)

print("Raw output statistics:")
print("Minimum:", raw.min())
print("Maximum:", raw.max())
print("Mean:", raw.mean())

Image.fromarray(raw).save("02_ASTRA_Raw.png")

# Controlled contrast correction
low, high = np.percentile(raw, [1, 99.8])

if high > low:
    corrected = np.clip(
        (raw.astype(np.float32) - low)
        / (high - low) * 255,
        0, 255
    ).astype(np.uint8)
else:
    corrected = raw.copy()

Image.fromarray(corrected).save(
    "03_ASTRA_Contrast.png"
)

print("\nDiagnostic complete!")
print("Created:")
print("01_Original.png")
print("02_ASTRA_Raw.png")
print("03_ASTRA_Contrast.png")
print("Contrast limits:", low, high)
