"""Pre-resize all images so the shorter side is 256 px.

Many DPD images are large (up to ~1440 px); decoding them every epoch is the main
bottleneck on a laptop. Training/eval transforms work on the cached copies unchanged.

    python scripts/prepare_cache.py --src data/DPD_Small/DPD_Small_dataset --dst data/cache_256
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

from PIL import Image

SHORT = 256


def resize_one(args):
    src, dst = args
    if os.path.exists(dst):
        return
    img = Image.open(src).convert("RGB")
    w, h = img.size
    s = SHORT / min(w, h)
    if s < 1:
        img = img.resize((round(w * s), round(h * s)), Image.BICUBIC)
    img.save(dst, format="JPEG", quality=95)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="../data/DPD_Small/DPD_Small_dataset")
    ap.add_argument("--dst", default="../data/cache_256")
    a = ap.parse_args()
    os.makedirs(a.dst, exist_ok=True)
    # keep original file names (incl. extension) so CSV paths resolve unchanged
    jobs = [(os.path.join(a.src, f), os.path.join(a.dst, f)) for f in os.listdir(a.src)]
    with ProcessPoolExecutor() as ex:
        list(ex.map(resize_one, jobs, chunksize=64))
    print(f"cached {len(jobs)} images -> {a.dst}")


if __name__ == "__main__":
    main()
