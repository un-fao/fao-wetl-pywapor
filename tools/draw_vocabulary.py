"""Draw the diagram of pywapor's words: project + recipe set = plan, and the layers it gives.

    python tools/draw_vocabulary.py             # the SVG and both PNGs
    python tools/draw_vocabulary.py --svg-only  # no browser needed

Writes to ``docs/images``:

* ``vocabulary.svg``, with a transparent background;
* ``vocabulary.png``, the same on white;
* ``vocabulary-transparent.png``, the same without a background.

The SVG needs nothing but Python. The PNGs are screenshots of it by Chrome,
Chromium or Edge: one that is installed is found, or name it with ``--browser``.

The recipes' inputs and preprocessing are written here by hand, the main ones
only. The names of the recipes and their layers are checked against
``src/pywapor/recipes/index.json``: when those change the script stops, and
``RECIPES`` is what to edit.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INDEX = ROOT / "src" / "pywapor" / "recipes" / "index.json"
OUT = ROOT / "docs" / "images"

# --- What the diagram says -------------------------------------------------

RECIPE_SET = "WaPOR3-L3-D"
FOLDER = "my_project"
AREA = "37.30, -0.76, 37.38, -0.68"
PERIOD = "2025-01-01 to 2025-01-10"


@dataclass(frozen=True)
class Recipe:
    name: str
    model: str
    #: A line of text each, at most three.
    inputs: tuple[str, ...]
    preprocessing: tuple[str, ...]
    #: ``{code: lines of text}``: one layer, or four of one line each.
    layers: dict[str, tuple[str, ...]]


RECIPES = (
    Recipe(
        "L3-se_root", "SE_root",
        inputs=("VIIRS, Sentinel-2,", "weather, elevation"),
        preprocessing=("cloud masks,", "smoothing over time,", "sharpening to 20 m"),
        layers={"L3-RSM-D": ("root zone", "soil moisture")},
    ),
    Recipe(
        "L3-etlook", "ETLook",
        inputs=("Sentinel-2, weather,", "soil moisture, radiation,", "rainfall, land cover, elevation"),
        preprocessing=("cloud masks,", "smoothing over time,", "one 20 m grid"),
        layers={
            "L3-E-D": ("evaporation",),
            "L3-T-D": ("transpiration",),
            "L3-I-D": ("interception",),
            "L3-AETI-D": ("E + T + I",),
        },
    ),
    Recipe(
        "L3-cfix", "C-Fix",
        inputs=("Sentinel-2, weather,", "soil moisture, radiation,", "land cover, elevation"),
        preprocessing=("cloud masks,", "smoothing over time"),
        layers={"L3-NPP-D": ("net primary", "production")},
    ),
    Recipe(
        "L3-ndvi_quality", "NDVI quality",
        inputs=("Sentinel-2",),
        preprocessing=("cloud masks",),
        layers={"L3-QUAL-NDVI-D": ("age of", "the NDVI")},
    ),
)

#: The recipe whose soil moisture others read, and those that do.
SOIL_MOISTURE_FROM = "L3-se_root"
SOIL_MOISTURE_TO = ("L3-etlook", "L3-cfix")

# --- How it looks ----------------------------------------------------------

WIDTH, HEIGHT = 760, 1226
PNG_SCALE = 2.5
BOX_OPACITY = 0.85

SANS = "Helvetica Neue, Helvetica, Arial, sans-serif"
MONO = "Menlo, Consolas, DejaVu Sans Mono, monospace"

INK, MUTED, WHITE = "#22303c", "#4d5b68", "#ffffff"
#: The line and the fill of each kind of box.
PROJECT = ("#5b4a8a", "#f1eef8")
SET = ("#1f6f8b", "#e4f0f4")
RECIPE = ("#a85b12", "#fdf1e3")
PLAN = ("#44546a", "#f3f5f8")
LAYER = ("#2f7d4f", "#e3f3e8")
LAYERS = (LAYER[0], "#f5fbf7")

#: Widths in bold Helvetica Neue, in ems: how long the gap in an outline is.
LABEL_WIDTH = {"Project": 3.445, "Recipe Set": 5.166, "Recipe": 3.313, "Plan": 2.092, "Layers": 3.186}
MONO_WIDTH = 0.602


def _n(value: float) -> str:
    return f"{value:.1f}".rstrip("0").rstrip(".")


class Drawing:
    def __init__(self):
        self.parts: list[str] = []

    def text(self, x, y, text, size, fill=INK, *, bold=False, mono=False, anchor="start"):
        self.parts.append(
            f'<text x="{_n(x)}" y="{_n(y)}" font-family="{MONO if mono else SANS}" font-size="{size}" '
            f'font-weight="{700 if bold else 400}" fill="{fill}" text-anchor="{anchor}">{text}</text>')

    def lines(self, x, y, lines, step=19, **kwargs):
        for i, line in enumerate(lines):
            self.text(x, y + i * step, line, 15, MUTED, **kwargs)

    def line(self, path, color, width=2.5):
        self.parts.append(
            f'<path d="{path}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round"/>')

    def head(self, x, y, color, *, size=9, down=False):
        """The head of an arrow, its point at ``x, y``."""
        half = _n(size * 0.6)
        sides = f"l-{half} -{size}h{_n(size * 1.2)}z" if down else f"l-{size} -{half}v{_n(size * 1.2)}z"
        self.parts.append(f'<path d="M{_n(x)} {_n(y)}{sides}" fill="{color}"/>')

    def box(self, x, y, w, h, colors, *, radius=8, width=1.5):
        stroke, fill = colors
        self.parts.append(
            f'<rect x="{_n(x)}" y="{_n(y)}" width="{_n(w)}" height="{_n(h)}" rx="{radius}" fill="{fill}" '
            f'fill-opacity="{BOX_OPACITY}" stroke="{stroke}" stroke-width="{width}"/>')

    def labelled_box(self, x, y, w, h, colors, label, size, *, name=None, radius=14, inset=22):
        """A box whose outline is open where its label, and a name behind it, stand on it."""
        stroke, fill = colors
        start, baseline, gap = x + inset, y + size * 0.35, size * 0.3
        end = start + LABEL_WIDTH[label] * size
        if name:
            name_x, name_size = end + size * 0.4, round(size * 0.82)
            end = name_x + len(name) * name_size * MONO_WIDTH
        self.parts.append(
            f'<rect x="{_n(x)}" y="{_n(y)}" width="{_n(w)}" height="{_n(h)}" rx="{radius}" fill="{fill}" '
            f'fill-opacity="{BOX_OPACITY}"/>')
        r = radius
        self.line(
            f"M{_n(end + gap)} {_n(y)}H{_n(x + w - r)}a{r} {r} 0 0 1 {r} {r}V{_n(y + h - r)}"
            f"a{r} {r} 0 0 1 -{r} {r}H{_n(x + r)}a{r} {r} 0 0 1 -{r} -{r}V{_n(y + r)}"
            f"a{r} {r} 0 0 1 {r} -{r}H{_n(start - gap)}", stroke, 2)
        self.text(start, baseline, label, size, stroke, bold=True)
        if name:
            self.text(name_x, baseline, name, name_size, bold=True, mono=True)

    def sign(self, x, y, sign):
        self.parts.append(f'<circle cx="{x}" cy="{y}" r="15" fill="{PLAN[0]}"/>')
        path = {"+": f"M{x - 7} {y}h14M{x} {y - 7}v14", "=": f"M{x - 7} {y - 4}h14M{x - 7} {y + 4}h14"}[sign]
        self.line(path, WHITE, 3)

    def svg(self, title: str, description: str) -> str:
        return "\n  ".join([
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" width="{WIDTH}" '
            f'height="{HEIGHT}" role="img" aria-labelledby="title description">',
            f'<title id="title">{title}</title>',
            f'<desc id="description">{description}</desc>',
            *self.parts,
        ]) + "\n</svg>\n"


# --- The boxes, from top to bottom -----------------------------------------


def draw_project(d: Drawing) -> None:
    d.labelled_box(10, 24, 740, 122, PROJECT, "Project", 26)
    d.text(28, 64, "where and when", 17, MUTED)
    for x, w, key, value in ((28, 160, "Folder", FOLDER), (196, 276, "Area", AREA), (480, 252, "Period", PERIOD)):
        d.box(x, 78, w, 52, (PROJECT[0], WHITE))
        d.text(x + 12, 99, key, 15, PROJECT[0], bold=True)
        d.text(x + 12, 120, value, 14.5, mono=True)


def draw_recipe_set(d: Drawing) -> None:
    d.labelled_box(10, 208, 740, 544, SET, "Recipe Set", 26, name=RECIPE_SET, inset=18)
    d.text(28, 248, "what: a group of recipes, for any area and period", 17, MUTED)
    color = RECIPE[0]
    middle = {}
    y = 280
    for recipe in RECIPES:
        h = {1: 66, 2: 86, 3: 104}[max(len(recipe.inputs), len(recipe.preprocessing))]
        middle[recipe.name] = y + h / 2
        d.labelled_box(62, y, 670, h, RECIPE, "Recipe", 17, name=recipe.name, radius=10, inset=16)
        for x, key, lines in ((78, "Inputs", recipe.inputs), (330, "Preprocessing", recipe.preprocessing),
                              (576, "Model", (recipe.model,))):
            d.text(x, y + 32, key, 15, color, bold=True)
            d.lines(x, y + 53, lines)
        for x in (290, 536):
            d.line(f"M{x} {y + 27}H{x + 17}", color, 2)
            d.head(x + 24, y + 27, color, size=8)
        y += h + 26
    # The soil moisture, down the left side: the farther the recipe, the farther out.
    for i, name in enumerate(SOIL_MOISTURE_TO):
        start, end = middle[SOIL_MOISTURE_FROM] + 12 - 24 * i, middle[name]
        d.parts.append('<g opacity="0.5">')
        d.line(f"M61 {_n(start)}H{46 - 16 * i}V{_n(end)}H53", color)
        d.head(61, end, color)
        d.parts.append("</g>")


def draw_plan_and_layers(d: Drawing) -> None:
    d.labelled_box(10, 814, 740, 160, PLAN, "Plan", 26)
    d.text(28, 854, "what a run builds: these recipes, over this area and period", 17, MUTED)
    d.box(28, 870, 704, 36, PROJECT)
    d.text(40, 893, FOLDER, 15, bold=True, mono=True)
    d.text(142, 893, "its area and period", 15, MUTED)
    # The label stands right of the first arrow.
    d.labelled_box(10, 1014, 740, 202, LAYERS, "Layers", 26, inset=116)
    d.text(28, 1197, "the output of a recipe: one variable each, per dekad", 17, MUTED)

    x = 28
    for recipe in RECIPES:
        w = 146 if len(recipe.layers) == 1 else 236
        center = x + w / 2
        d.box(x, 918, w, 40, RECIPE)
        d.text(center, 943, recipe.name, 14.5, bold=True, mono=True, anchor="middle")
        d.line(f"M{_n(center)} 959V1031", LAYER[0])
        d.head(center, 1038, LAYER[0], down=True)
        if len(recipe.layers) == 1:
            (code, lines), = recipe.layers.items()
            d.box(x, 1040, w, 126, LAYER)
            d.text(center, 1086, code, 15, bold=True, mono=True, anchor="middle")
            d.lines(center, 1110, lines, anchor="middle")
        else:
            d.box(x, 1040, w, 126, LAYERS, radius=10)
            for i, (code, lines) in enumerate(recipe.layers.items()):
                left, top = x + 6 + (i % 2) * 115, 1046 + (i // 2) * 59.5
                d.box(left, top, 109, 54.5, LAYER)
                d.text(left + 54.5, top + 24, code, 15, bold=True, mono=True, anchor="middle")
                d.lines(left + 54.5, top + 44, lines, anchor="middle")
        x += w + 10


def draw() -> str:
    d = Drawing()
    draw_project(d)
    d.sign(WIDTH // 2, 177, "+")
    draw_recipe_set(d)
    d.sign(WIDTH // 2, 783, "=")
    draw_plan_and_layers(d)
    return d.svg(
        "From project and recipe set to plan to layers in pywapor",
        f"A project (folder, area, period) and a recipe set ({RECIPE_SET}) together make a plan. Each recipe takes "
        f"inputs through preprocessing to a model, and outputs layers. {' and '.join(SOIL_MOISTURE_TO)} read the "
        f"soil moisture of {SOIL_MOISTURE_FROM}. "
        + " ".join(f"{r.name} runs {r.model} and outputs {', '.join(r.layers)}." for r in RECIPES))


def check_names() -> None:
    """Stop when the recipes or their layers are no longer the released ones."""
    index = json.loads(INDEX.read_text(encoding="utf-8"))
    released = {name: sorted(index["recipes"][name]["layers"]) for name in index["recipe_sets"][RECIPE_SET]}
    drawn = {recipe.name: sorted(recipe.layers) for recipe in RECIPES}
    if drawn != released:
        raise SystemExit(f"RECIPES is not what {RECIPE_SET} holds.\n  drawn:    {drawn}\n  released: {released}")


# --- The PNGs --------------------------------------------------------------


def find_browser() -> str:
    names = ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome", "msedge")
    paths = (
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
        "C:/Program Files/Google/Chrome/Application/chrome.exe",
        "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
    )
    for found in (*map(shutil.which, names), *(p for p in paths if Path(p).exists())):
        if found:
            return found
    raise SystemExit("No Chrome, Chromium or Edge found for the PNGs: name one with --browser, or use --svg-only.")


def screenshot(browser: str, svg: Path, png: Path, background: str) -> None:
    """``background`` is RRGGBBAA."""
    png.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        done = subprocess.run([
            browser, "--headless", "--disable-gpu", f"--user-data-dir={profile}",
            f"--force-device-scale-factor={PNG_SCALE}", f"--window-size={WIDTH},{HEIGHT}",
            f"--default-background-color={background}", f"--screenshot={png}", svg.as_uri(),
        ], capture_output=True, text=True, timeout=120)
    if not png.exists():
        raise SystemExit(f"{browser} made no {png.name}:\n{done.stderr}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--svg-only", action="store_true", help="leave the PNGs as they are")
    parser.add_argument("--browser", help="the Chrome, Chromium or Edge to make the PNGs with")
    args = parser.parse_args()

    check_names()
    browser = None if args.svg_only else args.browser or find_browser()
    OUT.mkdir(parents=True, exist_ok=True)
    svg = OUT / "vocabulary.svg"
    svg.write_text(draw(), encoding="utf-8")
    print(svg)
    if browser:
        for name, background in (("vocabulary.png", "ffffffff"), ("vocabulary-transparent.png", "00000000")):
            screenshot(browser, svg, OUT / name, background)
            print(OUT / name)


if __name__ == "__main__":
    main()
