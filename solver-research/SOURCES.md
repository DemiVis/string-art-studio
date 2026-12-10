# Test images: sources and licences

No image files are committed. `sart/testset.py` builds every test image at run
time, so the repository only carries code. Rendered comparison grids under
`results/` are derived works of these images.

| Name | Category | Source | Licence |
|---|---|---|---|
| astronaut | human portrait | scikit-image `data.astronaut()` (Eileen Collins, NASA) | Public domain |
| cameraman | human figure | scikit-image `data.camera()` (photo by Lav Varshney) | CC0 |
| bust | human portrait (synthetic) | procedural; approximate replica of the app's `samples.js` portrait | this repo (MIT) |
| cat | animal portrait | scikit-image `data.chelsea()` (photo by Stefan van der Walt) | CC0 |
| eagle | animal portrait | scikit-image `data.eagle()` (photo by Dayane Machado; downloaded by scikit-image on first use) | CC0 |
| horse | high-contrast silhouette | scikit-image `data.horse()` (Andreas Preuss) | CC0 |
| logo | sharp modern logo | procedural geometric mark | this repo (MIT) |
| coins | fine detail | scikit-image `data.coins()` (Greek coins, Pompeii) | No known copyright restrictions |
| rings | fine detail + tone ramp | procedural; approximate replica of the app's `samples.js` target | this repo (MIT) |
| flat | flat mid-tones | procedural flat grey shapes | this repo (MIT) |
| fog | low-contrast scene | procedural misty hills | this repo (MIT) |

Licence statements are those in scikit-image's own `skimage.data` docstrings
(version 0.26).

## Held out (final comparison only)

| Name | Category | Source | Licence |
|---|---|---|---|
| lincoln | human portrait (close-up) | Alexander Gardner, *Abraham Lincoln*, 8 Nov 1863, matte collodion print (O-77); [Wikimedia Commons file](https://commons.wikimedia.org/wiki/File:Abraham_Lincoln_O-77_matte_collodion_print.jpg), credit museums.fivecolleges.edu | Public domain (author died 1882; marked "Public domain", not copyrighted, on Commons) |

Downloaded at run time from `upload.wikimedia.org` and checked against a
pinned SHA-256 (the Commons SHA-1 matches too); cropped to the head.
Wikimedia Commons was blocked for most of the session; once it opened, its
API rate-limited this environment's shared address (HTTP 429), so only this
one portrait was fetched.

## Colour study only (`experiments/bakeoff/W3_colour/`)

| Name | Source | Licence |
|---|---|---|
| astronaut (colour) | scikit-image `data.astronaut()` (Eileen Collins, NASA), same crop as the grey version | Public domain |
| cat (colour) | scikit-image `data.chelsea()` (Stefan van der Walt), same crop | CC0 |
| coffee | scikit-image `data.coffee()` (Rachel Michetti, Pikolo Espresso Bar), crop 0,100,400 | CC0 |
| chart | procedural hue wheel, swatches, skin and grey ramps | this repo (MIT) |

