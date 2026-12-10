"""Colour test images (run-time only; nothing third-party is committed).

astronaut  scikit-image data.astronaut()  NASA, no known copyright restrictions (public domain)
cat        scikit-image data.chelsea()    CC0 (Stefan van der Walt)
coffee     scikit-image data.coffee()     CC0 (Rachel Michetti, Pikolo Espresso Bar)
chart      procedural (this repo, MIT): hue wheel, swatches and skin-tone ramp
Same crops as the grey test set where one exists. sRGB float64 in [0, 1].
"""
import numpy as np
from PIL import Image

NAMES = ['astronaut', 'cat', 'coffee', 'chart']


def _f(a):
    return np.asarray(a, np.float64) / 255.0


def _chart(n=1024):
    import colorsys
    y, x = np.mgrid[0:n, 0:n] / (n - 1.0)
    img = np.ones((n, n, 3)) * np.array([0.93, 0.92, 0.89])
    cx, cy = 0.5, 0.38
    r = np.hypot(x - cx, y - cy)
    th = (np.arctan2(y - cy, x - cx) / (2 * np.pi)) % 1.0
    ring = (r < 0.30) & (r > 0.13)
    hsv = np.stack([th, np.clip(0.35 + (0.30 - r) / 0.17 * 0.65, 0, 1) * 0 + 0.85,
                    np.clip(0.55 + (0.30 - r) / 0.17 * 0.45, 0, 1)], -1)
    from matplotlib.colors import hsv_to_rgb
    img[ring] = hsv_to_rgb(hsv)[ring]
    # swatch row (red, orange, yellow, green, teal, blue, purple, skin, brown)
    sw = [(0.80, 0.12, 0.12), (0.95, 0.55, 0.10), (0.96, 0.85, 0.15), (0.20, 0.62, 0.25),
          (0.10, 0.60, 0.62), (0.15, 0.30, 0.75), (0.50, 0.25, 0.65), (0.90, 0.72, 0.60),
          (0.45, 0.28, 0.16)]
    for i, c in enumerate(sw):
        x0 = 0.06 + i * 0.1
        m = (x > x0) & (x < x0 + 0.085) & (y > 0.76) & (y < 0.86)
        img[m] = c
    # skin-tone / grey ramp strips
    for j, (a, b) in enumerate([((0.30, 0.18, 0.12), (0.98, 0.84, 0.74)), ((0.05, 0.05, 0.05), (0.97, 0.97, 0.97))]):
        m = (x > 0.06) & (x < 0.94) & (y > 0.89 + 0.055 * j) & (y < 0.935 + 0.055 * j)
        t = ((x - 0.06) / 0.88)[..., None]
        img[m] = (np.array(a) * (1 - t) + np.array(b) * t)[m]
    return img


def _crop(a, top, left, s):
    return a[top:top + s, left:left + s]


def load(name):
    from skimage import data
    if name == 'astronaut':
        return _crop(_f(data.astronaut()), 0, 95, 330)
    if name == 'cat':
        return _crop(_f(data.chelsea()), 0, 90, 300)
    if name == 'coffee':
        return _crop(_f(data.coffee()), 0, 100, 400)
    if name == 'chart':
        return _chart()
    raise KeyError(name)


def frame(name, size, bg=(1.0, 1.0, 1.0)):
    """(size, size, 3) sRGB; outside the board circle = bg (board colour, sRGB)."""
    a = load(name)
    chans = [np.asarray(Image.fromarray((a[..., c] * 255).astype(np.float32), mode='F')
                        .resize((size, size), Image.LANCZOS), np.float64).clip(0, 255) / 255 for c in range(3)]
    out = np.stack(chans, -1)
    c = (size - 1) / 2.0
    yy, xx = np.mgrid[0:size, 0:size]
    out[(xx - c) ** 2 + (yy - c) ** 2 > c * c] = np.asarray(bg)
    return out
