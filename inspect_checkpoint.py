
import torch

path = "checkpoints/astra_resunet_backup.pt"

try:
    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    print("CHECKPOINT LOADED SUCCESSFULLY")
    print("Type:", type(checkpoint))

    if isinstance(checkpoint, dict):
        print("\nKEYS:", list(checkpoint.keys()))

        for key, value in checkpoint.items():
            if isinstance(value, torch.Tensor):
                print(key, ":", value.shape)
            elif isinstance(value, dict):
                print(key, ": dictionary with", len(value), "entries")
            else:
                print(key, ":", value)

except Exception as e:
    print("ERROR:", repr(e))
