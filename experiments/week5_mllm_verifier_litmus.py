"""Week-5 ISOLATED litmus test for the MLLM Verifier backbone
(llava-hf/llava-onevision-qwen2-0.5b-ov-hf), pipeline stage (6).

Standalone: does NOT import run_baseline.py or anything under pipeline/, adds no
flag, changes no orchestrator behaviour, writes nothing outside
results/experiments/week5_verifier_litmus/.

    envs/mllm/bin/python experiments/week5_mllm_verifier_litmus.py

History of this file (each iteration recorded so the reasoning is auditable):

  v1  single {"accept": bool, "reason": str} JSON call, 6 separate <image>
      tokens.  ->  VRAM broke: 6 AnyRes images = ~8.9k tokens, ~12.8GB reserved
      on the 6GB card, shared-memory thrash, ~240s per call.

  v2  same single-JSON call but 6 views tiled into ONE 2x3 montage image
      (option B).  ->  VRAM fixed (peak ~3.3GB reserved, ~13s per call, greedy
      byte-identical x3) BUT the verifier accepted 5/5 including both deliberate
      mismatches ("a red ceramic vase" vs a chair montage -> accept).
      Follow-up probe (week5_verifier_discrimination_probe.py) showed the 0.5B
      model's PERCEPTION and direct yes/no COMPARISON are both fine; only the
      structured {accept,reason} instruction-following head collapses to
      accept:true for anything short of an absurd mismatch.

  v3  (this file) DECOMPOSED verifier -- reuses only the prompt shapes the probe
      proved reliable, and lets Python (not the model) compute accept/reason:
        (a) identity question on the montage: "What single object is shown in
            this image? Answer with one or two words." -> string-match the
            answer against the object noun in the (English, refined) prompt.
        (b) for each colour/material attribute explicitly present in the refined
            prompt: "Does the image show a <attr> <object>? Answer yes or no."
        accept = identity_pass AND all(attribute_pass); reason is built in code.
      Still no reject/regenerate loop here -- that is the NEXT step and is gated
      on this file's stop criterion (see the session notes).

Stop criterion for v3 (fixed before the run, do not move):
  all 7 scenarios correct (4 true-accept + 3 true-reject) -> this design is
  final, proceed to the loop.  Any scenario wrong -> stop, report, do NOT tune.
"""

import datetime as _dt
import os
import re
import shutil
import subprocess
import sys
import threading
import time

import torch
from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_ID = os.path.join(
    PROJECT_ROOT, "third_party", "llava-onevision-qwen2-0.5b-ov-hf"
)
BASELINE = os.path.join(PROJECT_ROOT, "results", "baseline")
OUT_DIR = os.path.join(
    PROJECT_ROOT, "results", "experiments", "week5_verifier_litmus"
)
CARD_CAPACITY_MIB = 6144

# --- decomposed verifier config (litmus version; NOT yet promoted to
# --- pipeline/verifier/ -- kept inline so this file is fully self-contained) ---

# object nouns we expect in this project's prompt families. Multi-word entries
# first so "wall clock" wins over "clock". Matched as a substring of the
# (lower-cased) refined prompt; the LAST word is the head noun the model's
# free-form identity answer is checked against.
KNOWN_OBJECTS = [
    "wall clock", "candle holder", "desk lamp", "coffee table",
    "vase", "chair", "clock", "mug", "teapot", "lamp", "table", "desk",
    "bowl", "bottle", "plate", "cup", "horse", "bed", "shelf", "bookshelf",
]

COLORS = {
    "red", "orange", "yellow", "green", "blue", "purple", "violet", "pink",
    "black", "white", "brown", "gray", "grey", "gold", "golden", "silver",
    "beige", "tan", "turquoise", "navy",
}
MATERIALS = {
    "wood", "wooden", "metal", "metallic", "ceramic", "porcelain", "glass",
    "plastic", "brass", "bronze", "steel", "iron", "stone", "marble", "clay",
    "terracotta", "leather", "fabric", "concrete",
}

IDENTITY_Q = ("What single object is shown in this image? "
              "Answer with one or two words.")
ATTR_Q = "Does the image show a {attr} {obj}? Answer yes or no."


def parse_object(prompt):
    p = prompt.lower()
    for obj in KNOWN_OBJECTS:
        if obj in p:
            return obj
    # fallback: last noun-ish token
    toks = re.findall(r"[a-z]+", p)
    return toks[-1] if toks else prompt.strip().lower()


def parse_attributes(prompt):
    toks = re.findall(r"[a-z]+", prompt.lower())
    seen, colors, mats = set(), [], []
    for t in toks:
        if t in seen:
            continue
        seen.add(t)
        if t in COLORS:
            colors.append(t)
        elif t in MATERIALS:
            mats.append(t)
    return colors, mats


def yn(answer):
    """True=yes, False=no, None=unparseable."""
    a = answer.strip().lower()
    if a.startswith("yes") or re.match(r"^(sure|correct|it (is|does))\b", a):
        return True
    if a.startswith("no") or "not " in a[:12] or a.startswith("n,"):
        return False
    if "yes" in a and "no" not in a:
        return True
    if "no" in a and "yes" not in a:
        return False
    return None


# --------------------------------------------------------------------------- #
# system-wide VRAM sampler -- copied (NOT imported) from scripts/run_baseline.py
# --------------------------------------------------------------------------- #
class GpuSampler(threading.Thread):
    """Polls nvidia-smi for system-wide used VRAM (MiB) and keeps the max."""

    _SMI = None

    def __init__(self, interval=0.25):
        super().__init__(daemon=True)
        self.interval = interval
        self.peak_mb = None
        self._stop_evt = threading.Event()

    @classmethod
    def _smi_bin(cls):
        if cls._SMI is None:
            cls._SMI = (
                shutil.which("nvidia-smi")
                or ("/usr/lib/wsl/lib/nvidia-smi"
                    if os.path.exists("/usr/lib/wsl/lib/nvidia-smi") else "")
                or ""
            )
        return cls._SMI

    def _sample(self):
        smi = self._smi_bin()
        if not smi:
            return None
        try:
            out = subprocess.run(
                [smi, "--query-gpu=memory.used",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5,
            )
            if out.returncode == 0:
                return int(out.stdout.strip().splitlines()[0])
        except Exception:
            return None
        return None

    def run(self):
        while not self._stop_evt.is_set():
            v = self._sample()
            if v is not None:
                self.peak_mb = v if self.peak_mb is None else max(self.peak_mb, v)
            time.sleep(self.interval)

    def stop(self):
        self._stop_evt.set()
        self.join(timeout=2)


# --------------------------------------------------------------------------- #
class Tee:
    """Mirror stdout to a log file."""

    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, s):
        self.stdout.write(s)
        self.f.write(s)

    def flush(self):
        self.stdout.flush()
        self.f.flush()

    def close(self):
        self.f.close()


def build_montage(run_dir, cols=3, rows=2, n_max=6):
    """Tile up to 6 render views into ONE 2x3 grid image (option B).

    Keeps native 256px per cell -> montage is 768x512, ~1 image worth of
    LlavaOnevision AnyRes tokens instead of 6x that."""
    from PIL import Image

    rdir = os.path.join(run_dir, "renders")
    files = sorted(f for f in os.listdir(rdir) if f.endswith(".png"))[:n_max]
    cells = [Image.open(os.path.join(rdir, f)).convert("RGB") for f in files]
    w, h = cells[0].size
    montage = Image.new("RGB", (cols * w, rows * h), (255, 255, 255))
    for i, cell in enumerate(cells):
        montage.paste(cell, ((i % cols) * w, (i // cols) * h))
    return montage, files


def ask(model, processor, montage, question, max_new_tokens):
    """One image+text question, no system prompt (the shapes the probe proved
    reliable). Greedy. Returns the decoded answer string."""
    conversation = [
        {"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": question},
        ]},
    ]
    chat_text = processor.apply_chat_template(
        conversation, add_generation_prompt=True
    )
    inputs = processor(images=[montage], text=chat_text, return_tensors="pt").to(
        model.device, torch.float16
    )
    in_len = inputs["input_ids"].shape[1]
    with torch.no_grad():
        out = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
        )
    return processor.decode(out[0][in_len:], skip_special_tokens=True).strip()


def verify(model, processor, montage, ref_prompt):
    """Decomposed verifier. Returns dict with accept(bool), reason(str) built
    in Python, plus every raw sub-answer for the report."""
    obj = parse_object(ref_prompt)
    head = obj.split()[-1]
    colors, mats = parse_attributes(ref_prompt)

    t0 = time.time()
    id_ans = ask(model, processor, montage, IDENTITY_Q, 8)
    id_norm = id_ans.lower()
    identity_pass = head in id_norm or any(w in id_norm for w in obj.split())

    attr_results = []  # (label, attr, raw_answer, yn_bool_or_None, passed)
    for attr in colors + mats:
        raw = ask(model, processor, montage, ATTR_Q.format(attr=attr, obj=obj), 8)
        v = yn(raw)
        kind = "color" if attr in COLORS else "material"
        passed = v is True
        attr_results.append((kind, attr, raw, v, passed))
    dt = time.time() - t0

    attribute_pass = all(p for *_, p in attr_results)
    accept = identity_pass and attribute_pass

    bits = [f"identity: {'pass' if identity_pass else 'fail'} "
            f"(answer {id_ans!r} vs expected {obj!r})"]
    for kind, attr, raw, v, passed in attr_results:
        bits.append(f"{kind}: {'pass' if passed else 'fail'} "
                    f"(asked '{attr} {obj}?' -> {raw!r})")
    if not attr_results:
        bits.append("attributes: none stated in prompt -> skipped")
    reason = " | ".join(bits)

    return {
        "accept": accept, "reason": reason, "obj": obj,
        "identity_answer": id_ans, "identity_pass": identity_pass,
        "attr_results": attr_results, "attribute_pass": attribute_pass,
        "time_s": dt,
    }


def run_case(model, processor, title, ref_prompt, run_dir, expect, save_png=None):
    montage, files = build_montage(run_dir)
    if save_png:
        montage.save(save_png)
    r = verify(model, processor, montage, ref_prompt)

    want_accept = expect.strip().upper().startswith("ACCEPT")
    correct = (r["accept"] == want_accept)

    print("\n" + "=" * 78)
    print(f"CASE      : {title}")
    print(f"expect    : {expect}   (want accept={want_accept})")
    print(f"ref prompt: {ref_prompt!r}")
    print(f"parsed obj: {r['obj']!r}")
    print(f"montage   : {os.path.relpath(run_dir, PROJECT_ROOT)}/renders/  "
          f"({len(files)} views tiled 2x3)")
    print(f"sub-Q time: {r['time_s']:.1f}s   "
          f"({1 + len(r['attr_results'])} generate calls)")
    print("-" * 78)
    print(f"  identity Q -> raw answer : {r['identity_answer']!r}   "
          f"=> {'PASS' if r['identity_pass'] else 'FAIL'}")
    for kind, attr, raw, v, passed in r["attr_results"]:
        print(f"  {kind:8s} '{attr}' -> raw answer: {raw!r}   "
              f"yn={v}   => {'PASS' if passed else 'FAIL'}")
    if not r["attr_results"]:
        print("  (no colour/material attribute stated -> attribute step skipped)")
    print("-" * 78)
    print(f"VERDICT   : accept={r['accept']}   "
          f"[{'CORRECT' if correct else 'WRONG'} vs expectation]")
    print(f"reason    : {r['reason']}")
    return {"title": title, "correct": correct, "want_accept": want_accept,
            **r}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    ts = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    tee = Tee(os.path.join(OUT_DIR, f"{ts}.txt"))
    sys.stdout = tee

    print(f"week-5 MLLM verifier litmus  --  v3 decomposed  --  {ts}")
    print(f"model : {MODEL_ID}")
    if not os.path.isdir(MODEL_ID):
        print("FAIL: model dir missing -- see MODELS.md (manual browser download).")
        return 1
    if not torch.cuda.is_available():
        print("FAIL: torch.cuda.is_available() is False")
        return 1

    import transformers
    print(f"transformers {transformers.__version__}   torch {torch.__version__}")
    print(f"device: {torch.cuda.get_device_name(0)}   "
          f"capacity: {CARD_CAPACITY_MIB} MiB")
    print("\nVRAM note: LLaVA-OneVision-0.5B fp16, isolated stage, ONE 2x3 montage "
          "image per question (6 separate <image> tokens overflow the 6GB card). "
          "v2 montage measured ~3.3GB reserved peak; v3 adds more (shorter) "
          "generate calls at the same input size -- confirming below.")

    sampler = GpuSampler()
    sampler.start()
    torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = LlavaOnevisionForConditionalGeneration.from_pretrained(
        MODEL_ID, dtype=torch.float16
    ).to("cuda")
    model.eval()
    print(f"\nloaded in {time.time() - t0:.1f}s")
    print(f"VRAM after load : reserved "
          f"{torch.cuda.max_memory_reserved() / 1024**2:.0f} MiB / "
          f"allocated {torch.cuda.max_memory_allocated() / 1024**2:.0f} MiB")

    vase_fa = os.path.join(BASELINE, "20260828-224927-triposr-prompt")
    chair = os.path.join(BASELINE, "20260828-224046-triposr-a-chair")
    clock = os.path.join(BASELINE, "20260828-224741-triposr-a-decorative-wall-clock")
    mug = os.path.join(BASELINE, "20260828-224341-triposr-a-mug")

    # refined (English) prompts as they were actually written by the week-3
    # refiner into each run dir -- this is what stage (6) sees in the real
    # pipeline (raw Persian never reaches the verifier; it is translated at
    # stage 1).
    P_VASE = "A decorative vase with a floral pattern."
    P_CHAIR = ("A solid wooden chair with a smooth finish, neutral color, and a "
               "simple rectangular shape, centered on a plain background under "
               "soft studio lighting.")
    P_CLOCK = ("A vintage brass wall clock with a floral patterned dial and a "
               "polished finish, centered on a neutral background.")
    P_MUG = ("A white ceramic mug with a smooth finish, round shape, and a "
             "simple design.")

    cases = [
        # (title, ref_prompt, run_dir, expectation)
        ("1. Persian vase (refined EN)  ->  its own montage",
         P_VASE, vase_fa, "ACCEPT"),
        ("2. chair (refined EN)  ->  its own montage",
         P_CHAIR, chair, "ACCEPT"),
        ("3. wall clock (refined EN)  ->  its own montage",
         P_CLOCK, clock, "ACCEPT"),
        ("4. mug (refined EN)  ->  its own montage",
         P_MUG, mug, "ACCEPT"),
        ("5. MISMATCH: 'a blue chair'  ->  vase montage",
         "a blue chair", vase_fa, "REJECT"),
        ("6. MISMATCH: 'a red ceramic vase'  ->  chair montage",
         "a red ceramic vase", chair, "REJECT"),
        ("7. MISMATCH (plausible): 'a wooden chair'  ->  wall-clock montage",
         "a wooden chair", clock, "REJECT"),
    ]

    results = []
    for i, c in enumerate(cases):
        png = os.path.join(OUT_DIR, f"{ts}_montage_case{i + 1}.png")
        results.append(run_case(model, processor, *c, save_png=png))

    # stability: re-run case 1 twice more; greedy => identical verdict+reason
    print("\n" + "#" * 78)
    print("STABILITY CHECK -- case 1 run 3x total, greedy should be identical")
    print("#" * 78)
    sig = [(results[0]["accept"], results[0]["reason"])]
    for _ in range(2):
        r = run_case(model, processor, "1. (repeat) vase -> own montage",
                     P_VASE, vase_fa, "ACCEPT")
        sig.append((r["accept"], r["reason"]))
    print("\n" + "-" * 78)
    print(f"case-1 (accept,reason) identical across 3 runs: {len(set(sig)) == 1}")
    if len(set(sig)) != 1:
        for i, s in enumerate(sig):
            print(f"  run {i}: {s!r}")

    sampler.stop()
    n_calls = sum(1 + len(r["attr_results"]) for r in results) + 2 * (
        1 + len(results[0]["attr_results"]))
    print("\n" + "=" * 78)
    print(f"VRAM (whole litmus, ~{n_calls} generate calls, 2x3 montage input):")
    print(f"  torch reserved  peak : "
          f"{torch.cuda.max_memory_reserved() / 1024**2:.0f} MiB")
    print(f"  torch allocated peak : "
          f"{torch.cuda.max_memory_allocated() / 1024**2:.0f} MiB")
    print(f"  nvidia-smi system peak: {sampler.peak_mb} MiB / {CARD_CAPACITY_MIB}")

    print("\n" + "=" * 78)
    print("SCENARIO RESULTS:")
    n_ok = 0
    for r in results:
        n_ok += r["correct"]
        print(f"  [{'OK ' if r['correct'] else 'BAD'}]  "
              f"want_accept={str(r['want_accept']):5s}  got={str(r['accept']):5s}  "
              f"{r['title']}")
    print("-" * 78)
    print(f"STOP CRITERION: {n_ok}/{len(results)} scenarios correct "
          f"-> {'PASS (all correct) -- proceed to the loop' if n_ok == len(results) else 'FAIL -- stop, report, do not tune'}")

    del model
    torch.cuda.empty_cache()
    sys.stdout = tee.stdout
    tee.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
