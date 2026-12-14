
import numpy as np
from PIL import Image
from infer_astra import load_astra_model, restore_image

model, device = load_astra_model(
    "checkpoints/astra_resunet.pt"
)

tests = {
    "REAL PHOTO": "test_image.jpg.jpeg",
    "SYNTHETIC PHOTO": "data/val/noisy/00000.png"
}

for name, path in tests.items():
    original = np.array(
        Image.open(path).convert("RGB")
    )

    restored = restore_image(original, model, device)

    print("\n", name)
    print("Input mean:", original.mean())
    print("Output mean:", restored.mean())
    print("Output min:", restored.min())
    print("Output max:", restored.max())
    print("Output percentiles:",
          np.percentile(restored, [50, 90, 99, 99.9]))

    filename = name.replace(" ", "_")
    Image.fromarray(restored).save(
        f"{filename}_RESULT.png"
    )

print("\nCOMPARISON COMPLETE")
