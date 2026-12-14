
import torch
from astra_model import ResidualUNet

checkpoint = torch.load(
    "checkpoints/astra_resunet_backup.pt",
    map_location="cpu",
    weights_only=False
)

model = ResidualUNet(base=checkpoint["base"])

result = model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True
)

model.eval()

print("MODEL COMPATIBILITY VERIFIED")
print("Architecture: Residual U-Net")
print("Base channels:", checkpoint["base"])
print("Epoch:", checkpoint["epoch"])
print("Missing keys:", result.missing_keys)
print("Unexpected keys:", result.unexpected_keys)
