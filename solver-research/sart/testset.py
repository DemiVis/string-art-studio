"""The shared test set.

Every image is produced at run time, either drawn procedurally here or loaded
from scikit-image's bundled public-domain / CC0 sample photos, so the
repository ships no third-party image files. Licences are listed in
`SOURCES.md` next to this package.

All images are returned as square float64 arrays in [0, 1], grey, *sRGB
encoded* (i.e. what a photo file holds), 1 = white. They are not masked to
the board circle: framing is the caller's job (see `frame`).
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

SRC = 1024  # native size the procedural images are drawn at

# name -> (category, one-line description)
CATALOG = {
    'astronaut': ('human portrait', 'head-and-shoulders photo, NASA (public domain)'),
    'cameraman': ('human figure', 'man with camera against sky, CC0'),
    'bust':      ('human portrait (synthetic)', "replica of the app's procedural portrait sample"),
    'cat':       ('animal portrait', "cat's face, fine whiskers, CC0"),
    'eagle':     ('animal portrait', 'dark bird on mid-grey background, CC0'),
    'horse':     ('high-contrast silhouette', 'black horse on white, CC0'),
    'logo':      ('sharp modern logo', 'procedural flat geometric mark'),
    'coins':     ('fine detail', 'grid of small coins, no known restrictions'),
    'rings':     ('fine detail + tone ramp', "replica of the app's 'target' sample"),
    'flat':      ('flat mid-tones', 'procedural flat grey shapes'),
    'fog':       ('low-contrast scene', 'procedural misty hills, 0.55..0.9 range'),
}
NAMES = list(CATALOG)

# Held out: added after every method was chosen, used only in the final
# comparison (E07) to check that the conclusions carry over to a close-up
# portrait, the most common string-art subject. Fetched at run time.
HELD_OUT = {
    'lincoln': ('human portrait (close-up)', 'Alexander Gardner, 1863, public domain (Wikimedia Commons)'),
}
_LINCOLN = ('https://upload.wikimedia.org/wikipedia/commons/a/ab/Abraham_Lincoln_O-77_matte_collodion_print.jpg',
            'sha256:f5e79a35f74b54e0435dfc87f5956d6917725e2f5b8c17932ecf5bad704e29b2')


def _grey(rgb):
    rgb = np.asarray(rgb, dtype=np.float64)
    if rgb.ndim == 2:
        return rgb
    rgb = rgb[..., :3]
    # Rec.709 luma on encoded values: the same conversion the app uses
    return rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722


def _to01(a):
    a = np.asarray(a, dtype=np.float64)
    return a / 255.0 if a.max() > 1.5 else a


def _resize(a, n):
    im = Image.fromarray(np.clip(a * 255.0, 0, 255).astype(np.float32), mode='F')
    return np.asarray(im.resize((n, n), Image.LANCZOS), dtype=np.float64).clip(0, 255) / 255.0


def _crop(a, top, left, size):
    return a[top:top + size, left:left + size]


# ── photos (scikit-image sample data) ────────────────────────────────────
def _astronaut():
    from skimage import data
    return _crop(_grey(_to01(data.astronaut())), 0, 95, 330)


def _cameraman():
    from skimage import data
    return _crop(_to01(data.camera()), 0, 0, 512)


def _cat():
    from skimage import data
    return _crop(_grey(_to01(data.chelsea())), 0, 90, 300)


def _eagle():
    from skimage import data
    return _crop(_to01(data.eagle()), 230, 180, 1150)


def _coins():
    from skimage import data
    return _crop(_to01(data.coins()), 0, 40, 303)


def _horse():
    from skimage import data
    h = data.horse().astype(np.float64)          # 1 = background (white), 0 = horse
    out = np.ones((540, 540))
    out[106:106 + h.shape[0], 70:70 + h.shape[1]] = h
    return out


# ── procedural images ────────────────────────────────────────────────────
def _ss_draw(fn, bg=1.0, ss=3):
    """Draw with PIL at ss x supersampling, return SRC x SRC floats."""
    n = SRC * ss
    im = Image.new('F', (n, n), float(bg))
    fn(ImageDraw.Draw(im), n)
    return np.asarray(im.resize((SRC, SRC), Image.BOX), dtype=np.float64)


def _xy(n=SRC):
    y, x = np.mgrid[0:n, 0:n] / (n - 1.0)
    return x, y


def _logo():
    def draw(d, n):
        s = n / 1000.0
        # bold ring
        d.ellipse([170 * s, 170 * s, 830 * s, 830 * s], fill=0.08)
        d.ellipse([255 * s, 255 * s, 745 * s, 745 * s], fill=1.0)
        # solid triangle cutting through the ring
        d.polygon([(500 * s, 300 * s), (690 * s, 640 * s), (310 * s, 640 * s)], fill=0.08)
        # three bars underneath
        for k in range(3):
            y0 = (680 + 28 * k) * s
            d.rectangle([380 * s, y0, 620 * s, y0 + 14 * s], fill=0.08)
        # a mid-grey accent square
        d.rectangle([600 * s, 230 * s, 700 * s, 330 * s], fill=0.45)
    return _ss_draw(draw)


def _flat():
    def draw(d, n):
        s = n / 1000.0
        d.rectangle([0, 0, n, n], fill=0.82)
        d.ellipse([140 * s, 160 * s, 600 * s, 620 * s], fill=0.55)
        d.rectangle([420 * s, 380 * s, 860 * s, 820 * s], fill=0.40)
        d.polygon([(200 * s, 860 * s), (480 * s, 560 * s), (640 * s, 900 * s)], fill=0.66)
    return _ss_draw(draw)


def _fog():
    x, y = _xy()
    img = 0.90 - 0.10 * y                       # pale sky, slightly darker low down
    rng = np.random.default_rng(7)
    for k, (base, amp, tone) in enumerate([(0.50, 0.06, 0.80), (0.60, 0.05, 0.72),
                                           (0.72, 0.04, 0.64), (0.85, 0.03, 0.56)]):
        ph = rng.uniform(0, 2 * np.pi, 3)
        ridge = base + amp * (np.sin(2 * np.pi * 1.3 * x + ph[0])
                              + 0.5 * np.sin(2 * np.pi * 3.1 * x + ph[1])
                              + 0.25 * np.sin(2 * np.pi * 7.3 * x + ph[2]))
        hill = 1.0 / (1.0 + np.exp(-(y - ridge) / 0.004))
        haze = 0.03 * (y - ridge).clip(0, None) / 0.2   # mist pooling in valleys
        img = img * (1 - hill) + (tone + haze) * hill
    # a lone tree on the nearest ridge for a little detail
    tree = ((x - 0.68) ** 2 / 0.0004 + (y - 0.70) ** 2 / 0.004) < 1
    img[tree] = 0.52
    return img.clip(0, 1)


def _bust():
    """Approximate replica of samples.js 'portrait' (not pixel-identical)."""
    x, y = _xy()
    S = 1.0
    img = 0.851 + (0.553 - 0.851) * y           # vertical background gradient
    cx, cy = 0.5, 0.46

    def ell(ax, ay, rx, ry):
        return ((x - ax) / rx) ** 2 + ((y - ay) / ry) ** 2 < 1

    # shoulders: region under two bezier-ish arcs, approximated by an ellipse
    shoulders = (((x - cx) / 0.47) ** 2 + ((y - 1.06) / 0.40) ** 2 < 1) & (y > 0.66)
    img[shoulders] = 0.155
    img[(abs(x - cx) < 0.075) & (y > cy + 0.12) & (y < cy + 0.28)] = 0.49   # neck
    img[ell(cx, cy - 0.045, 0.215, 0.255)] = 0.13                            # hair
    face = ell(cx, cy, 0.155, 0.205)
    r = np.hypot(x - (cx - 0.05), y - (cy - 0.07)) / 0.24
    tone = np.interp(r, [0, 0.65, 1.0], [0.86, 0.66, 0.42])
    img[face] = tone[face]
    fringe = ell(cx, cy - 0.155, 0.163, 0.085) & (y < cy - 0.155)
    img[fringe] = 0.13
    for s in (-1, 1):
        ex, ey = cx + s * 0.062, cy - 0.025
        img[ell(ex, ey, 0.033, 0.017)] = 0.94
        img[np.hypot(x - ex, y - ey) < 0.0145] = 0.15
        brow = (abs(y - (ey - 0.048 + 25 * (x - ex) ** 2)) < 0.0045) & (abs(x - ex) < 0.04)
        img[brow] = 0.2
    nose = (abs(x - (cx + 0.012 - 0.3 * (y - cy - 0.02) ** 2 * 10)) < 0.004) & (y > cy - 0.01) & (y < cy + 0.05)
    img[nose] = img[nose] * 0.6
    mouth = (abs(y - (cy + 0.104 + 0.012 * (1 - ((x - cx) / 0.045) ** 2))) < 0.0055) & (abs(x - cx) < 0.045)
    img[mouth] = 0.36
    return img.clip(0, 1)


def _rings():
    """Approximate replica of samples.js 'target'."""
    x, y = _xy()
    cx = cy = 0.5
    r = np.hypot(x - cx, y - cy)
    th = np.arctan2(y - cy, x - cx) % (2 * np.pi)
    img = np.ones_like(x)
    spokes = (r < 0.46) & ((np.floor(th / (2 * np.pi / 72)) % 2) == 1)
    img[spokes] = 0.067
    img[r < 0.33] = 1.0
    for i in range(8, 0, -1):
        img[r < 0.33 * i / 8.5] = 0.082 if i % 2 else 1.0
    ramp = (abs(x - cx) < 0.22) & (abs(y - cy) < 0.055)
    img[ramp] = ((x[ramp] - (cx - 0.22)) / 0.44)
    return img.clip(0, 1)


def _lincoln():
    import pooch
    url, h = _LINCOLN
    path = pooch.retrieve(url, h, fname='lincoln_gardner_1863.jpg', path=pooch.os_cache('sart-testset'),
                          downloader=pooch.HTTPDownloader(
                              headers={'User-Agent': 'string-art-research/0.1 (test-set fetch)'}))
    with Image.open(path) as im:
        a = np.asarray(im.convert('RGB'), np.float64) / 255.0
    return _crop(_grey(a), 170, 300, 1600)


_MAKERS = {
    'astronaut': _astronaut, 'cameraman': _cameraman, 'bust': _bust, 'cat': _cat,
    'eagle': _eagle, 'horse': _horse, 'logo': _logo, 'coins': _coins,
    'rings': _rings, 'flat': _flat, 'fog': _fog, 'lincoln': _lincoln,
}
_cache: dict[str, np.ndarray] = {}


def load(name: str) -> np.ndarray:
    """Square grey sRGB-encoded image in [0, 1] at its native resolution."""
    if name not in _cache:
        _cache[name] = np.ascontiguousarray(_MAKERS[name]().clip(0, 1))
    return _cache[name]


def frame(name: str, size: int, bg: float = 1.0) -> np.ndarray:
    """The image resized to size x size with everything outside the board
    circle set to `bg` -- the same framing the app applies at zoom 1."""
    a = _resize(load(name), size)
    c = (size - 1) / 2.0
    yy, xx = np.mgrid[0:size, 0:size]
    a[(xx - c) ** 2 + (yy - c) ** 2 > c * c] = bg
    return a
