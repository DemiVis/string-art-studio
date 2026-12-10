"""Thread colours (sRGB hex, deliberately a bit duller than screen primaries,
as real thread is), palettes and the per-image palette picker."""
import numpy as np
from skimage import color

HEX = dict(Y='#f2d21b', C='#0a9fd4', M='#cc2a7d', K='#111111', W='#e8e8e8',
           R='#c8261f', G='#2e9c3c', B='#1f4fb4')
GREY_BOARD = '#7b7b7b'          # linear 0.20, the two-tone board of the grey work
WHITE_BOARD = '#ffffff'

# fixed palettes: name -> (board hex, [layer keys bottom -> top])
FIXED = {
    'cmyk-white':  (WHITE_BOARD, ['Y', 'C', 'M', 'K']),
    'rgbkw-grey':  (GREY_BOARD, ['W', 'R', 'G', 'B', 'K']),
    'cmykw-grey':  (GREY_BOARD, ['W', 'Y', 'C', 'M', 'K']),
    'grey2':       (GREY_BOARD, ['W', 'K']),          # reference: no colour thread at all
}

# a plausible shop catalogue of thread colours (sRGB hex)
CATALOGUE = ['#c8261f', '#e8590c', '#f2d21b', '#a5c93a', '#2e9c3c', '#0f6b3a', '#0a9fd4',
             '#1f4fb4', '#14285c', '#6a3c9c', '#cc2a7d', '#f09ab4', '#7a4a2a', '#c8946a',
             '#e8c9a0', '#6e7f3a', '#8a1f2e', '#2a8c8c']


def lab_of(hexes):
    rgb = np.array([[int(h[k:k + 2], 16) for k in (1, 3, 5)] for h in hexes]) / 255.0
    return color.rgb2lab(rgb[None])[0]


def adaptive(img_srgb, mask, n_hues=3, k=10, seed=0, board=GREY_BOARD):
    """k-means in Lab on the picture, keep the most chromatic populous clusters,
    snap each to the nearest catalogue thread; returns layer keys + extra hex."""
    from scipy.cluster.vq import kmeans2
    lab = color.rgb2lab(img_srgb)[mask]
    rng = np.random.default_rng(seed)
    sub = lab[rng.choice(len(lab), min(len(lab), 20000), replace=False)]
    cent, lbl = kmeans2(sub, k, minit='++', seed=seed)
    pop = np.bincount(lbl, minlength=k) / len(lbl)
    chroma = np.hypot(cent[:, 1], cent[:, 2])
    cat = lab_of(CATALOGUE)
    chosen = []
    for i in np.argsort(-(pop * chroma ** 1.5)):
        j = int(np.argmin(np.linalg.norm(cat - cent[i], axis=1)))
        if all(np.linalg.norm(cat[j] - cat[c]) > 25 for c in chosen):
            chosen.append(j)
        if len(chosen) == n_hues:
            break
    chosen.sort(key=lambda j: -cat[j][0])            # lightest first (bottom)
    return [CATALOGUE[j] for j in chosen]
