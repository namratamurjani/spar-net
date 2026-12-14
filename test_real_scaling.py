
import numpy as np
from PIL import Image
from infer_astra import load_astra_model, restore_image

print("Loading ASTRA...")
model, device = load_astra_model(
    "checkpoints/astra_resunet.pt"
)

original = np.array(
    Image.open("test_image.jpg.jpeg").convert("RGB")
)

# Test different input brightness levels
factors = [0.15, 0.187, 0.22, 0.30]

print("\nTesting brightness calibration...")

for factor in factors:
    calibrated = np.clip(
        original.astype(np.float32) * factor,
        0, 255
    ).astype(np.uint8)

    restored = restore_image(calibrated, model, device)

    print(f"\nFactor: {factor}")
    print("Input mean:", calibrated.mean())
    print("Output mean:", restored.mean())
    print("Output percentiles:",
          np.percentile(restored, [50, 90, 99, 99.9]))
    print("Output maximum:", restored.max())

    Image.fromarray(calibrated).save(
        f"CALIBRATED_INPUT_{factor}.png"
    )

    Image.fromarray(restored).save(
        f"CALIBRATED_OUTPUT_{factor}.png"
    )

print("\nALL TESTS COMPLETED!")
