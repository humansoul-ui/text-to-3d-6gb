"""TASK 33 Part B -- build the human-evaluation instrument. NO GPU, NO data
collection, NO simulated responses -- this script only produces the blank
instrument (image sheets, answer key, response form, instructions, scorer).

Uses the EXISTING neutral-material renders
(results/week7_hunyuan_sweep/renders_{triposr,hunyuan}/item<NN>/view_*.png,
Task 19) -- no new rendering, no pipeline change.

Montage tiling deliberately REPLICATES pipeline/verifier/verify.py's
build_montage() (3 cols x 2 rows, sorted view_*.png order, white canvas) byte-
for-byte in its algorithm, but is reimplemented locally rather than imported:
importing verify.py forces `import torch` + a transformers model class at
module load, which this GPU-free, human-facing script has no other need for.
KNOWN_OBJECTS / parse_object are copied verbatim from verify.py for the same
reason -- keep them in sync by hand if verify.py's list ever changes.

Left/right backbone assignment is randomised PER ITEM with a fixed, recorded
seed (random.Random(seed), independent of numpy's RNG used elsewhere in this
project's eval scripts). No filename or pixel content in the sheet reveals
the assignment; it lives only in answer_key.csv, a separate file.

    envs/eval_metrics/bin/python scripts/eval/build_human_eval.py
"""

import csv
import datetime as _dt
import json
import os
import random
import subprocess
import sys

from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "eval"))
import final_ablation_sweep as S  # noqa: E402  (stdlib only; EN_PROMPTS)

RENDERS = {
    "triposr": os.path.join(ROOT, "results", "week7_hunyuan_sweep", "renders_triposr"),
    "hunyuan": os.path.join(ROOT, "results", "week7_hunyuan_sweep", "renders_hunyuan"),
}
OUT_ROOT = os.path.join(ROOT, "results", "eval", "human_eval")
RANDOMIZATION_SEED = 20260911  # fixed, recorded

# ---- copied verbatim from pipeline/verifier/verify.py (see module docstring
# for why this is a copy, not an import) ----
KNOWN_OBJECTS = [
    "wall clock", "tape measure", "candle holder",
    "vase", "chair", "clock", "mug", "teapot", "horse",
    "table", "sofa", "bed", "plate", "bowl", "wrench", "screwdriver",
]
_KNOWN_BY_SPECIFICITY = sorted(
    KNOWN_OBJECTS, key=lambda o: (len(o.split()), len(o)), reverse=True
)


def parse_object(text):
    import re
    p = text.lower()
    for obj in _KNOWN_BY_SPECIFICITY:
        if re.search(r"\b" + re.escape(obj) + r"\b", p):
            return obj
    return None


def build_montage(renders_dir, cols=3, rows=2, n_max=6):
    """Byte-identical algorithm to verify.py's build_montage()."""
    files = sorted(f for f in os.listdir(renders_dir) if f.lower().endswith(".png"))[:n_max]
    if not files:
        raise SystemExit(f"[build_human_eval] no view_*.png found in {renders_dir}")
    cells = [Image.open(os.path.join(renders_dir, f)).convert("RGB") for f in files]
    w, h = cells[0].size
    montage = Image.new("RGB", (cols * w, rows * h), (255, 255, 255))
    for i, cell in enumerate(cells):
        montage.paste(cell, ((i % cols) * w, (i // cols) * h))
    return montage


def _commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return None


def main():
    ts = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = os.path.join(OUT_ROOT, ts)
    sheets_dir = os.path.join(out_dir, "sheets")
    os.makedirs(sheets_dir, exist_ok=True)

    rng = random.Random(RANDOMIZATION_SEED)

    parsed = {i: parse_object(S.EN_PROMPTS[i - 1]) for i in range(1, 21)}
    n_none = sum(1 for v in parsed.values() if v is None)
    if n_none:
        bad = [i for i, v in parsed.items() if v is None]
        raise SystemExit(f"[build_human_eval] STOP -- parse_object returned None for "
                         f"items {bad}; the object noun for the Q2/Q3 wording would be "
                         f"undefined for these items.")

    answer_key_rows = []
    sheet_meta = []
    GUTTER = 12  # px, plain grey divider between the two montages, itself uninformative

    for item in range(1, 21):
        m_tri = build_montage(os.path.join(RENDERS["triposr"], f"item{item:02d}"))
        m_hun = build_montage(os.path.join(RENDERS["hunyuan"], f"item{item:02d}"))
        assert m_tri.size == m_hun.size, f"item {item}: montage size mismatch"
        w, h = m_tri.size

        # left/right assignment, randomised per item, fixed seed
        left_is_triposr = rng.random() < 0.5
        left_img, right_img = (m_tri, m_hun) if left_is_triposr else (m_hun, m_tri)
        left_backbone = "triposr" if left_is_triposr else "hunyuan"
        right_backbone = "hunyuan" if left_is_triposr else "triposr"

        sheet = Image.new("RGB", (2 * w + GUTTER, h), (128, 128, 128))
        sheet.paste(left_img, (0, 0))
        sheet.paste(right_img, (w + GUTTER, 0))
        sheet_path = os.path.join(sheets_dir, f"item_{item:02d}.png")
        sheet.save(sheet_path)

        answer_key_rows.append(dict(item=item, left_backbone=left_backbone,
                                    right_backbone=right_backbone,
                                    prompt=S.EN_PROMPTS[item - 1], object=parsed[item]))
        sheet_meta.append(dict(item=item, filename=f"item_{item:02d}.png",
                               width=sheet.size[0], height=sheet.size[1]))

    # ---- answer_key.csv (kept as a separate file from sheets/) ----
    with open(os.path.join(out_dir, "answer_key.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["item", "left_backbone", "right_backbone",
                                          "prompt", "object"])
        w.writeheader()
        for r in answer_key_rows:
            w.writerow(r)

    # ---- response form: CSV template ----
    template_cols = ["rater_id", "item", "q1_better_match", "q2_left_recognisable",
                     "q3_right_recognisable", "notes"]
    with open(os.path.join(out_dir, "response_form_template.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(template_cols)
        for item in range(1, 21):
            w.writerow(["", item, "", "", "", ""])

    # ---- response form: self-contained HTML page ----
    html = _build_html_form(answer_key_rows)
    with open(os.path.join(out_dir, "response_form.html"), "w") as f:
        f.write(html)

    # ---- instructions.md ----
    with open(os.path.join(out_dir, "instructions.md"), "w") as f:
        f.write(_instructions_md())

    # ---- copy the scorer's sibling location note + meta ----
    meta = dict(
        task="Task 33 Part B -- human evaluation instrument (F1, F2)",
        generated=_dt.datetime.now().isoformat(timespec="seconds"),
        commit=_commit(),
        randomization_seed=RANDOMIZATION_SEED,
        randomization_method="random.Random(seed).random() < 0.5 per item, in item order 1..20",
        n_items=20,
        sheets_dir=os.path.relpath(sheets_dir, ROOT),
        sheet_filenames=[m["filename"] for m in sheet_meta],
        no_backbone_label_in_filenames=True,
        source_renders=RENDERS,
        items_13_and_18_included_unlabelled=True,
        note_on_items_13_18=(
            "Items 13 (Hunyuan: degenerate near-cubic block) and 18 (TripoSR: "
            "unrecognisable tangle) are included in the normal 1..20 flow, at "
            "whatever left/right position this run's RNG assigned them, with no "
            "special marking anywhere in the sheet, filename, or instructions."
        ),
    )
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"[build_human_eval] wrote {out_dir}/")
    print(f"  sheets/item_01.png .. item_20.png  ({len(sheet_meta)} sheets)")
    print(f"  answer_key.csv, response_form_template.csv, response_form.html, "
          f"instructions.md, meta.json")
    print(f"  randomization_seed = {RANDOMIZATION_SEED}")
    # sanity: confirm no filename/collision leaks the assignment
    for r in answer_key_rows[:3]:
        print(f"    item {r['item']:2}: left={r['left_backbone']:8} right={r['right_backbone']:8} "
              f"(filename item_{r['item']:02d}.png carries no such information)")
    return out_dir


def _build_html_form(answer_key_rows):
    items_json = json.dumps([{"item": r["item"], "object": r["object"], "prompt": r["prompt"]}
                             for r in answer_key_rows])
    return """<!doctype html>
<html><head><meta charset="utf-8"><title>3D Generation Evaluation</title>
<style>
body{font-family:system-ui,sans-serif;max-width:900px;margin:2em auto;padding:0 1em;}
.item{border:1px solid #ccc;border-radius:8px;padding:1em;margin-bottom:1.5em;}
.item img{max-width:100%;border:1px solid #999;}
.row{margin:0.5em 0;}
label{margin-right:1em;}
input[type=text]{width:100%;box-sizing:border-box;}
#raterRow{margin-bottom:1.5em;}
button{padding:0.6em 1.2em;font-size:1em;}
</style></head>
<body>
<h1>3D Generation Evaluation</h1>
<p>See <code>instructions.md</code> before starting. Load each
<code>sheets/item_NN.png</code> file using the button in that item's box below
(these are separate image files next to this HTML page -- browsers can't list
a folder automatically, so you pick each file once).</p>
<div id="raterRow">
  <label>Rater ID: <input type="text" id="raterId" placeholder="e.g. R1"></label>
</div>
<div id="items"></div>
<button onclick="downloadCsv()">Save responses as CSV</button>
<script>
const ITEMS = __ITEMS_JSON__;
const container = document.getElementById('items');
ITEMS.forEach(function(it){
  const div = document.createElement('div');
  div.className = 'item';
  div.innerHTML = `
    <h3>Item ${it.item}</h3>
    <p><b>Description:</b> ${it.prompt}</p>
    <input type="file" accept="image/*" onchange="loadImg(event, ${it.item})">
    <div><img id="img_${it.item}" style="display:none"></div>
    <div class="row">Which image better matches this description?
      <label><input type="radio" name="q1_${it.item}" value="Left"> Left</label>
      <label><input type="radio" name="q1_${it.item}" value="Right"> Right</label>
      <label><input type="radio" name="q1_${it.item}" value="Neither"> Neither</label>
    </div>
    <div class="row">Is the LEFT image recognisably a ${it.object}?
      <label><input type="radio" name="q2_${it.item}" value="yes"> Yes</label>
      <label><input type="radio" name="q2_${it.item}" value="no"> No</label>
    </div>
    <div class="row">Is the RIGHT image recognisably a ${it.object}?
      <label><input type="radio" name="q3_${it.item}" value="yes"> Yes</label>
      <label><input type="radio" name="q3_${it.item}" value="no"> No</label>
    </div>
    <div class="row">Notes (optional): <input type="text" id="notes_${it.item}"></div>
  `;
  container.appendChild(div);
});
function loadImg(evt, item){
  const f = evt.target.files[0];
  if (!f) return;
  const img = document.getElementById('img_'+item);
  img.src = URL.createObjectURL(f);
  img.style.display = 'block';
}
function val(name){
  const el = document.querySelector(`input[name="${name}"]:checked`);
  return el ? el.value : '';
}
function downloadCsv(){
  const raterId = document.getElementById('raterId').value || 'UNKNOWN';
  let rows = [['rater_id','item','q1_better_match','q2_left_recognisable',
               'q3_right_recognisable','notes']];
  ITEMS.forEach(function(it){
    rows.push([raterId, it.item, val('q1_'+it.item), val('q2_'+it.item),
               val('q3_'+it.item), (document.getElementById('notes_'+it.item).value||'').replace(/,/g,';')]);
  });
  const csv = rows.map(r => r.join(',')).join('\\n');
  const blob = new Blob([csv], {type:'text/csv'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `response_${raterId}.csv`;
  document.body.appendChild(a);
  a.click();
  a.remove();
}
</script>
</body></html>
""".replace("__ITEMS_JSON__", items_json)


def _instructions_md():
    return """# Rater instructions -- 3D generation shape evaluation

## What you are looking at

For each of 20 items you will see ONE image sheet (`sheets/item_NN.png`)
containing two square 2x3 grids of grey renders, side by side, separated by a
thin grey divider. Each grid shows the SAME 3D object from 6 different
camera angles (not 6 different objects) -- a 2x3 tile "contact sheet" of one
mesh, generated automatically, not by hand.

**You are judging SHAPE ONLY.** The renders are deliberately flat neutral
grey with no colour or texture -- this is by design (a controlled
comparison), not a rendering bug. Do not penalise or credit an image for
being grey.

**There is no time limit.** Take as long as you need per item. It is fine to
zoom in on the image file itself before answering.

## What to answer, per item

1. **"Which image better matches this description: `<the item's short text
   description, shown on the sheet or the response page>`?"** -- Left,
   Right, or Neither. **"Neither" is a completely legitimate answer** if
   both are bad, both are about equally good/bad, or neither one clearly
   resembles the described object -- do not force a pick.
2. **"Is the LEFT image recognisably a `<object>`?"** -- Yes/No. Judge this
   independently of question 1: an image can be a recognisable `<object>`
   even if the other side matches the full description better (e.g. right
   colour/detail is not being judged here, only "would a person call this a
   `<object>` looking at it").
3. **"Is the RIGHT image recognisably a `<object>`?"** -- Yes/No, same
   standard as question 2, judged independently.

Questions 2 and 3 are the ones that matter most for this study -- they are
the direct human counterpart of an automated question this project also asks
a vision-language model, so answer them as your own independent, careful
judgement of shape recognisability, not a guess at what the "correct" answer
might be.

## How to submit

Either:
- fill in `response_form_template.csv` by hand (one row per item, already
  numbered 1-20), or
- open `response_form.html` in a browser, load each item's image file when
  prompted, answer the three questions, then click "Save responses as CSV"
  at the end (it writes one CSV file with everything, no server, no data
  leaves your machine).

Please put your name/initials in the `rater_id` field (or the "Rater ID" box
in the HTML form) so multiple raters' responses can be told apart -- it does
not need to be your real name, just a consistent short label.

## What NOT to do

- Do not try to guess which generation method made which image, or which
  side is "the real one" -- there is no ground-truth reference and guessing
  the pipeline is not the task.
- Do not skip items. If you are genuinely unsure, answer as best you can and
  use the notes field.
"""


if __name__ == "__main__":
    main()
