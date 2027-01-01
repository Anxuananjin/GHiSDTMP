# -*- coding: utf-8 -*-
"""GHiSDTMP icon — flat two-color type mark on a transparent plate:
red "Ghi" + blue "!" (HarmonyOS Sans SC Bold). No background, no gradients,
no glow, no shadows.
Outputs: ghisdtmp_1024.png, ghisdtmp_preview.png (256), ghisdtmp.ico (7 sizes).
"""
from PIL import Image, ImageDraw, ImageFont

S = 1024
FONT = r"C:\Windows\Fonts\HarmonyOS_Sans_SC_Bold.ttf"
OUT = r"I:\Program Files\DeepseekCodex\GHiSDTMP-v0.0.1\assets"

RED = (224, 58, 47)
BLUE = (46, 107, 255)
TARGET_W = 860
TRACKING = -0.01


def layout(txt, target_w):
    def measure(size):
        f = ImageFont.truetype(FONT, size)
        w = sum(f.getlength(c) for c in txt) + TRACKING * size * (len(txt) - 1)
        return w, f
    size = 400
    for _ in range(6):
        w, f = measure(size)
        size = int(size * target_w / max(w, 1))
    w, f = measure(size)
    return size, w, f


def main():
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    size, w, f = layout("Ghi!", TARGET_W)
    asc, desc = f.getmetrics()
    h = asc + desc
    x = (S - w) / 2
    y = S / 2 - h / 2
    for ch in "Ghi":
        d.text((x, y), ch, font=f, fill=RED + (255,))
        x += f.getlength(ch) + TRACKING * size
    d.text((x, y), "!", font=f, fill=BLUE + (255,))

    im.save(OUT + r"\ghisdtmp_1024.png")
    im.resize((256, 256), Image.LANCZOS).save(OUT + r"\ghisdtmp_preview.png")
    # preview on dark and light plates for checking legibility
    for name, bg in (("dark", (14, 14, 16, 255)), ("light", (255, 255, 255, 255))):
        p = Image.new("RGBA", (256, 256), bg)
        p.alpha_composite(im.resize((256, 256), Image.LANCZOS))
        p.convert("RGB").save(OUT + rf"\ghisdtmp_on_{name}.png")
    sizes = [(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (24, 24), (16, 16)]
    im.resize((256, 256), Image.LANCZOS).save(OUT + r"\ghisdtmp.ico", format="ICO", sizes=sizes)
    print("font size", size, "text width", round(w), "->", OUT)


if __name__ == "__main__":
    main()
