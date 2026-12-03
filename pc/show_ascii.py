import sys
from pathlib import Path

from PIL import Image

p = Path(__file__).resolve().parent / "results" / "mnist_recon.png"
im = Image.open(p).convert("L")
w, h = im.size
cols = w // 30
ch = " .:-=+*#%@"

def band(y0):
    return [[im.getpixel((x, y)) / 255.0 for x in range(w)] for y in range(y0, y0 + 28)]

top = band(0)
bot = band(34)

lo, hi = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, 4)
for k in range(lo, min(cols, hi)):
    print(f"--- sample {k} ---   original   |   reconstruction")
    for y in range(28):
        a = "".join(ch[min(9, int(top[y][k * 30 + x] * 10))] for x in range(28))
        b = "".join(ch[min(9, int(bot[y][k * 30 + x] * 10))] for x in range(28))
        print(a + " | " + b)
    print()
