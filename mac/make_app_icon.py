"""Draws the app icon: a tablet holding a stack of model layers, cabled to the Mac.

A 16x16 pixel grid in the exo logo's yellow (the dashboard's --exo-yellow) on black, scaled
to 1024x1024 with nearest-neighbour so the pixels stay square. Run from the repo root:

    python3 mac/make_app_icon.py
"""

from pathlib import Path

from PIL import Image

EXO_YELLOW = (0xFF, 0xDE, 0x00)
BLACK = (0x00, 0x00, 0x00)
SIZE = 1024
GRID = """
................
................
................
..###########...
.#...........#..
.#..#######..#..
.#...........#..
.#..#######..###
.#...........#..
.#..#######..#..
.#...........#..
..###########...
................
................
................
................
"""
OUTPUT = Path(__file__).resolve().parent.parent / "Sources/Assets.xcassets/AppIcon.appiconset/AppIcon.png"

rows = GRID.strip("\n").split("\n")
pixels = Image.new("RGB", (len(rows[0]), len(rows)), BLACK)
for y, row in enumerate(rows):
    for x, cell in enumerate(row):
        if cell == "#":
            pixels.putpixel((x, y), EXO_YELLOW)
pixels.resize((SIZE, SIZE), Image.NEAREST).save(OUTPUT)
print(OUTPUT)
