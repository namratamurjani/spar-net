
import torch
import numpy as np
import torch.nn.functional as F
from astra_model import ResidualUNet


def load_astra_model(path, device=None):
    device = device or (
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    ckpt = torch.load(
        path,
        map_location=device,
        weights_only=False
    )

    model = ResidualUNet(ckpt.get("base", 24)).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    return model, device


@torch.inference_mode()
def restore_image(rgb_uint8, model, device):
    arr = np.asarray(rgb_uint8, dtype=np.float32) / 255.0

    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)

    h, w = x.shape[-2:]
    ph, pw = (-h) % 8, (-w) % 8

    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")

    y = model(x)[..., :h, :w].squeeze(0).permute(1, 2, 0).cpu().numpy()

    return np.clip(y * 255, 0, 255).astype(np.uint8)
