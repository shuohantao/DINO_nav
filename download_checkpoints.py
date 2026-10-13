"""Cache the frozen DINOv2-S/14 checkpoint and verify its feature outputs."""
import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path,
                        help="Torch cache root (default: TORCH_HOME or repository .cache/torch)")
    args = parser.parse_args()
    if args.cache_dir is not None:
        os.environ["TORCH_HOME"] = str(args.cache_dir.expanduser().resolve())
    os.environ.setdefault("TORCH_HOME", str(Path(__file__).resolve().parent / ".cache" / "torch"))

    import numpy as np
    from navigation import Dino

    print(f"Loading DINOv2-S/14 into {os.environ['TORCH_HOME']}", flush=True)
    # Uses the same pinned Torch Hub source and checkpoint as the pipeline.
    # A populated cache is reused; the first run downloads from GitHub and Meta.
    dino = Dino()
    patches, descriptor = dino(np.zeros((224, 224, 3), dtype=np.uint8))
    if patches.shape != (16, 16, 384) or descriptor.shape != (384,):
        raise RuntimeError(f"Unexpected DINO feature shapes: {patches.shape}, {descriptor.shape}")
    if not np.isfinite(patches).all() or not np.isfinite(descriptor).all():
        raise RuntimeError("Non-finite DINO features")
    print(f"Checkpoint ready on {dino.device}: patches={patches.shape}, CLS={descriptor.shape}", flush=True)


if __name__ == "__main__":
    main()
