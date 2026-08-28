"""Build a raw-vs-refined contact sheet from a compare run.

Run with the sdturbo venv (it has Pillow):
    envs/sdturbo/bin/python scripts/eval/_contact_sheet.py <run_dir>

<run_dir> must contain pairs.jsonl (written by refiner_compare.py) and, per row,
<NN>_<slug>/raw.png and <NN>_<slug>/refined.png. Output: <run_dir>/contact_sheet.png
(one row per prompt: raw image | refined image, with the prompt texts above).
"""

import json
import os
import sys

from PIL import Image, ImageDraw, ImageFont


def _font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _wrap(draw, text, font, max_w):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if draw.textlength(t, font=font) <= max_w:
            cur = t
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines or [""]


def main():
    run_dir = sys.argv[1]
    rows = [json.loads(l) for l in open(os.path.join(run_dir, "pairs.jsonl"), encoding="utf-8")]

    thumb = 384
    pad = 16
    text_h = 96
    font = _font(15)
    font_b = _font(16)

    row_h = text_h + thumb + pad
    sheet_w = pad * 3 + thumb * 2
    sheet_h = pad + row_h * len(rows)
    sheet = Image.new("RGB", (sheet_w, sheet_h), "white")
    draw = ImageDraw.Draw(sheet)

    for i, r in enumerate(rows):
        y0 = pad + i * row_h
        sub = os.path.join(run_dir, r["dir"])
        # header text
        draw.text((pad, y0), f"{i + 1:2d}. RAW: {r['raw']}", fill="black", font=font_b)
        rl = _wrap(draw, f"REFINED: {r['refined']}", font, sheet_w - 2 * pad)
        for j, ln in enumerate(rl[:3]):
            draw.text((pad, y0 + 22 + j * 18), ln, fill=(140, 40, 40), font=font)
        if r.get("fallback"):
            draw.text((sheet_w - 160, y0), "[FALLBACK]", fill=(200, 0, 0), font=font_b)

        yimg = y0 + text_h
        for k, name in enumerate(("raw.png", "refined.png")):
            x = pad + k * (thumb + pad)
            fp = os.path.join(sub, name)
            if os.path.exists(fp):
                im = Image.open(fp).convert("RGB").resize((thumb, thumb))
                sheet.paste(im, (x, yimg))
            else:
                draw.rectangle([x, yimg, x + thumb, yimg + thumb], outline="gray")
                draw.text((x + 8, yimg + 8), "(missing)", fill="gray", font=font)

    out = os.path.join(run_dir, "contact_sheet.png")
    sheet.save(out)
    print(f"contact sheet: {out}  ({sheet_w}x{sheet_h}, {len(rows)} rows)")


if __name__ == "__main__":
    main()
