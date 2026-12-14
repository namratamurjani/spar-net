
import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def make_clean(size, rng):
    yy, xx = np.mgrid[0:size, 0:size]
    clean = np.zeros((size, size, 3), dtype=np.float32)

    # Realistic coloured night-sky background
    base = rng.uniform(0.18, 0.34)
    tint = rng.uniform([0.82, 0.94, 0.96],
                       [1.02, 1.10, 1.18])

    gradient_x = (xx / size - 0.5) * rng.uniform(-0.045, 0.045)
    gradient_y = (yy / size - 0.5) * rng.uniform(-0.045, 0.045)

    background = base + gradient_x + gradient_y
    clean[:] = background[..., None] * tint

    # Broad diffuse sky glow / Milky Way-like structure
    for _ in range(rng.integers(1, 4)):
        cx, cy = rng.uniform(0, size, 2)
        theta = rng.uniform(0, np.pi)
        sx = rng.uniform(size * 0.15, size * 0.55)
        sy = rng.uniform(size * 0.025, size * 0.12)

        dx = xx - cx
        dy = yy - cy

        xr = dx * np.cos(theta) + dy * np.sin(theta)
        yr = -dx * np.sin(theta) + dy * np.cos(theta)

        nebula = np.exp(
            -(xr**2 / (2 * sx**2) + yr**2 / (2 * sy**2))
        )

        colour = rng.uniform([0.7, 0.8, 0.85], [1.1, 1.1, 1.2])
        clean += nebula[..., None] * rng.uniform(0.008, 0.045) * colour

    # Subtle diffuse clouds
    for _ in range(rng.integers(1, 5)):
        cx, cy = rng.uniform(0, size, 2)
        sx, sy = rng.uniform(size * 0.04, size * 0.18, 2)

        cloud = np.exp(
            -((xx-cx)**2 / (2*sx**2)
              + (yy-cy)**2 / (2*sy**2))
        )

        clean += cloud[..., None] * rng.uniform(0.003, 0.018)

    # Stars: many faint stars and a few bright stars
    count = rng.integers(180, 480)

    for _ in range(count):
        x, y = rng.uniform(0, size, 2)
        sigma = rng.uniform(0.45, 1.5)

        # Power-law-like brightness distribution
        amp = 0.012 + 0.95 * rng.random()**3.5

        colour = rng.uniform([0.72, 0.78, 0.82],
                             [1.0, 1.0, 1.0])

        d2 = (xx-x)**2 + (yy-y)**2

        core = np.exp(-d2 / (2*sigma**2))
        halo = np.exp(-d2 / (2*(sigma*2.8)**2))

        clean += core[..., None] * amp * colour
        clean += halo[..., None] * amp * 0.10 * colour

    return np.clip(clean, 0, 1)


def corrupt(clean, rng):
    h, w, _ = clean.shape

    # Photon shot noise
    scale = rng.uniform(250, 900)
    noisy = rng.poisson(
        np.clip(clean, 0, 1) * scale
    ).astype(np.float32) / scale

    # Camera read noise
    noisy += rng.normal(
        0, rng.uniform(0.003, 0.015), clean.shape
    ).astype(np.float32)

    # Mild sensor pattern noise
    row_noise = rng.normal(0, 0.002, (h, 1, 1))
    col_noise = rng.normal(0, 0.002, (1, w, 1))

    noisy += row_noise.astype(np.float32)
    noisy += col_noise.astype(np.float32)

    # Hot pixels
    n = rng.integers(8, 45)
    ys = rng.integers(0, h, n)
    xs = rng.integers(0, w, n)

    noisy[ys, xs] += rng.uniform(0.15, 0.8, (n, 1))

    return np.clip(noisy, 0, 1)


def save(out, split, count, size, seed):
    rng = np.random.default_rng(seed)

    clean_dir = out / split / "clean"
    noisy_dir = out / split / "noisy"

    clean_dir.mkdir(parents=True, exist_ok=True)
    noisy_dir.mkdir(parents=True, exist_ok=True)

    for i in range(count):
        clean = make_clean(size, rng)
        noisy = corrupt(clean, rng)

        Image.fromarray(
            (clean * 255).astype("uint8")
        ).save(clean_dir / f"{i:05}.png")

        Image.fromarray(
            (noisy * 255).astype("uint8")
        ).save(noisy_dir / f"{i:05}.png")

    print(f"{split}: generated {count} paired images")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--out", default="data")
    parser.add_argument("--train", type=int, default=1200)
    parser.add_argument("--val", type=int, default=150)
    parser.add_argument("--size", type=int, default=256)

    args = parser.parse_args()

    out = Path(args.out)

    save(out, "train", args.train, args.size, 1234)
    save(out, "val", args.val, args.size, 5678)
