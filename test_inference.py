
from pathlib import Path
import numpy as np
from PIL import Image
from infer_astra import load_astra_model, restore_image

# Load trained ASTRA model
checkpoint = "checkpoints/astra_resunet.pt"
input_path = "test_image.jpg.jpeg"
output_path = "ASTRA_AI_Enhanced.png"

print("Loading ASTRA model...")

model, device = load_astra_model(checkpoint)

print("Model loaded on:", device)

# Load original photograph
image = Image.open(input_path).convert("RGB")
original = np.array(image)

print("Image dimensions:", original.shape)

# Run restoration
print("Processing image...")
enhanced = restore_image(original, model, device)

# Save result
Image.fromarray(enhanced).save(output_path)

print("ASTRA AI processing completed!")
print("Saved:", output_path)
