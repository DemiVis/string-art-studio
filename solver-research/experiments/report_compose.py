"""Labelled figures for APPROACHES.md and the report page, composed from
the tiles of report_figures.py and the studies' own contact sheets.

    python experiments/report_compose.py

Writes results/report/fig_*.jpg.
"""
import json
import os

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results')
TILES = os.path.join(RES, 'report', 'tiles')
OUT = os.path.join(RES, 'report')
FONT = os.path.join(os.path.dirname(__import__('matplotlib').__file__), 'mpl-data', 'fonts', 'ttf')
META = json.load(open(os.path.join(OUT, 'tiles.json')))

NAMES = {'app': 'the app today', 'greedy': 'physical greedy', 'greedy_stop': 'greedy + stop',
         'A': 'A: perceptual greedy', 'B': 'B: annealing', 'C': 'C: beam search',
         'D': 'D: global relaxation', 'X_classic': 'E: eye engine',
         'tt_greedy': 'two-tone, greedy', 'tt_E': 'two-tone, eye engine',
         'rec_greedy': 'standard, greedy + stop', 'rec_E': 'standard, eye engine',
         'api': 'standard, eye engine'}
SHORT = {'tt_greedy': 'greedy', 'tt_E': 'eye engine', 'rec_greedy': 'greedy + stop', 'rec_E': 'eye engine',
         'api': 'eye engine'}


def font(size, bold=False):
    return ImageFont.truetype(os.path.join(FONT, 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'), size)


def tile(img, px, lines, cap=46):
    """A tile with up to two caption lines under it."""
    img = img.convert('RGB').resize((px, px), Image.LANCZOS)
    g = Image.new('RGB', (px, px + cap), 'white')
    g.paste(img, (0, 0))
    d = ImageDraw.Draw(g)
    for i, s in enumerate(lines[:2]):
        d.text((4, px + 3 + 21 * i), s, fill=(20, 20, 20), font=font(16, bold=(i == 0)))
    return g


def grid(rows, gap=8):
    w = max(sum(t.width for t in r) + gap * (len(r) - 1) for r in rows)
    h = sum(max(t.height for t in r) for r in rows) + gap * (len(rows) - 1)
    g = Image.new('RGB', (w, h), 'white')
    y = 0
    for r in rows:
        x = 0
        for t in r:
            g.paste(t, (x, y))
            x += t.width + gap
        y += max(t.height for t in r) + gap
    return g


def result_tile(entry, name, px, crop=False):
    m = META[f'{entry}_{name}']
    f = os.path.join(TILES, f'{entry}_{name}{"_1m" if crop else ""}.jpg')
    if crop:
        return tile(Image.open(f), px, [f'{SHORT.get(entry, NAMES[entry])}, 1 m', 'centre of the piece'])
    return tile(Image.open(f), px, [NAMES[entry], f"dL {m['dL_2m']:.2f}, {m['lines']} lines"])


def photo_tile(name, px):
    return tile(Image.open(os.path.join(TILES, f'photo_{name}.jpg')), px, [name, 'photo, seen at 2 m'])


def sheet_crop(path, col, row, cell, trim=16):
    """One cell of a contact sheet, minus the strip at its top that holds the sheet's own label."""
    im = Image.open(path)
    x, y = col * cell, row * cell
    return im.crop((x + trim // 2, y + trim, x + cell - trim // 2, y + cell))


def save(g, name):
    g.save(os.path.join(OUT, name), quality=84)
    print(name, g.size)


def main():
    px = 300
    # hero: photo / app / recommended build with the eye engine
    imgs = ['lincoln', 'cat', 'bust', 'cameraman']
    save(grid([[photo_tile(n, px) for n in imgs], [result_tile('app', n, px) for n in imgs],
               [result_tile('api', n, px) for n in imgs]]), 'fig_hero.jpg')
    # solver families, black on white, 4000 lines
    fam = ['app', 'greedy', 'greedy_stop', 'A', 'B', 'C', 'D', 'X_classic']
    save(grid([[photo_tile('cat', 250)] + [result_tile(e, 'cat', 250) for e in fam],
               [photo_tile('lincoln', 250)] + [result_tile(e, 'lincoln', 250) for e in fam]]),
         'fig_families.jpg')
    # two-tone: greedy vs eye engine, with 1 m crops
    rows = []
    for n in ['lincoln', 'cat', 'bust']:
        rows.append([photo_tile(n, 260), result_tile('tt_greedy', n, 260), result_tile('tt_E', n, 260),
                     result_tile('tt_greedy', n, 260, crop=True), result_tile('tt_E', n, 260, crop=True)])
    save(grid(rows), 'fig_twotone.jpg')
    # the recommended build
    imgs = ['lincoln', 'cat', 'horse', 'bust']
    save(grid([[photo_tile(n, 260), result_tile('app', n, 260), result_tile('rec_greedy', n, 260),
                result_tile('api', n, 260), result_tile('api', n, 260, crop=True)] for n in imgs]),
         'fig_build.jpg')
    # interior nails (W1 contact sheet: rows lincoln, astronaut, cat; 6 cells of 380 px)
    sh = os.path.join(RES, 'bakeoff', 'W1_geometry', 'sheet_tt_2ring_4000.jpg')
    rows = []
    for r, n in enumerate(['lincoln', 'astronaut', 'cat']):
        rows.append([tile(sheet_crop(sh, 0, r, 380), 260, [f'{n}: rim 240', 'two-tone, eye engine, 2 m']),
                     tile(sheet_crop(sh, 3, r, 380), 260, ['rim 240 + 2 rings', '348 nails, 2 m']),
                     tile(sheet_crop(sh, 1, r, 380), 260, ['rim 240, 1 m', 'centre crop']),
                     tile(sheet_crop(sh, 4, r, 380), 260, ['rim + rings, 1 m', 'centre crop'])])
    save(grid(rows), 'fig_interior.jpg')
    # colour (W3 contact sheet at 4000 lines: 7 cells of 380 px)
    sh = os.path.join(RES, 'bakeoff', 'W3_colour', 'contact_4000.jpg')
    cols = [(0, 'photo', ''), (1, 'app: CMYK on white', ''), (3, 'ours: CMY + K on white', ''),
            (5, 'ours: palette on grey', 'white + 3-4 hues + black'), (6, 'ours: grey two-tone', 'white + black')]
    rows = []
    for r, n in enumerate(['astronaut', 'cat', 'coffee']):
        rows.append([tile(sheet_crop(sh, c, r, 380), 250, [a if c else n, b or ('4000 lines' if c else '')])
                     for c, a, b in cols])
    save(grid(rows), 'fig_colour.jpg')
    # mixed widths (W2 sheet: 1 m centre crops, rows astronaut and cat, 7 cells of 420 px)
    sh = os.path.join(RES, 'bakeoff', 'W2_widths', 'sheet_4000_1m.jpg')
    if os.path.exists(sh):
        cols = [(0, 'photo'), (1, '0.2 mm'), (2, '0.3 mm'), (3, '0.45 mm'), (4, '0.3 + 0.15 mm'),
                (5, 'two-tone 0.2 / 0.2'), (6, 'two-tone 0.45 / 0.3')]
        rows = [[tile(sheet_crop(sh, c, r, 420), 210, [a, f'{n}, 1 m' if c else 'centre, 1 m'])
                 for c, a in cols] for r, n in enumerate(['astronaut', 'cat'])]
        save(grid(rows), 'fig_widths.jpg')


if __name__ == '__main__':
    main()
