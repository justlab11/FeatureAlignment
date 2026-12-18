"""
Builds data/mnist_color_32: MNIST digits on plain coloured backgrounds, an intermediate source between plain MNIST (no background) and
SVHN (real photographs). Each image gets a uniformly random solid background colour and a random digit colour, resampled until the two
differ in brightness by at least MIN_CONTRAST (as in SVHN, where the digit is always readable). The MNIST intensity is the digit's alpha.
Same folder layout and file names as data/mnist_32 (class folders of .heif files), 32x32 RGB. Deterministic.

    python experiments/ablations/tsne_demo/make_color_mnist.py [classes, e.g. 4 5 6]   (files that exist are skipped, so several can run at once)
"""
import os
import sys

import numpy as np
import pillow_heif
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
SRC, DST = os.path.join(ROOT, "data", "mnist_32"), os.path.join(ROOT, "data", "mnist_color_32")
MIN_CONTRAST = 0.35
LUMA = np.array([0.299, 0.587, 0.114])
pillow_heif.register_heif_opener()


def colors(rng):
    while True:
        bg, fg = rng.random(3), rng.random(3)
        if abs(bg @ LUMA - fg @ LUMA) >= MIN_CONTRAST:
            return bg, fg


def main():
    n = 0
    for cls in (sys.argv[1:] or sorted(os.listdir(SRC))):
        os.makedirs(os.path.join(DST, cls), exist_ok=True)
        for name in sorted(os.listdir(os.path.join(SRC, cls))):
            out = os.path.join(DST, cls, name)
            if os.path.exists(out):
                continue
            alpha = np.asarray(Image.open(os.path.join(SRC, cls, name)).convert("L").resize((32, 32), Image.BILINEAR), dtype=np.float32)[..., None] / 255.0
            rng = np.random.default_rng((int(cls) * 1_000_003 + int(os.path.splitext(name)[0])) % (2 ** 32))
            bg, fg = colors(rng)
            img = (alpha * fg + (1 - alpha) * bg) * 255
            Image.fromarray(img.round().astype(np.uint8), "RGB").save(out, quality=-1)
            n += 1
    print(f"wrote {n} images to {DST}")


if __name__ == "__main__":
    main()
