"""Save a single camera exposure. Depth PNGs store millimetres, zero means missing."""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import sdk


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=("tree", "ornaments", "snowmen"), default="tree")
    p.add_argument("--engine", choices=("mujoco", "isaac"), default="mujoco")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", type=Path, default=Path("frames"))
    args = p.parse_args()
    with sdk.make(args.task, engine=args.engine, limit=5) as env:
        obs, _ = env.reset(seed=args.seed)
        images = {k: (v.copy(), obs["depth"][k].copy()) for k, v in obs["images"].items()}
        env.step({"finish": True})
    args.out.mkdir(parents=True, exist_ok=True)
    for name, (rgb, depth) in images.items():
        valid = np.isfinite(depth) & (depth > 0)
        mm = np.where(valid, np.clip(np.rint(depth * 1000), 1, 65535), 0).astype(np.uint16)
        Image.fromarray(rgb).save(args.out / f"{name}_rgb.png")
        Image.fromarray(mm).save(args.out / f"{name}_depth_mm.png")
        # Fixed display range 0–2 m. The 16-bit depth file above keeps the full range.
        palette = cv2.applyColorMap(np.clip(255 - mm.astype(float) * 255 / 2000, 0, 255).astype(np.uint8),
                                    cv2.COLORMAP_TURBO)
        palette[~valid] = 0
        Image.fromarray(palette[:, :, ::-1]).save(args.out / f"{name}_preview.png")
        print(name, rgb.shape, rgb.dtype, depth.shape, depth.dtype,
              f"{valid.mean():.1%} valid depth")
    print(args.out.resolve())


if __name__ == "__main__":
    main()
