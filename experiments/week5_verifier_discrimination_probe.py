"""Week-5 follow-up probe. The montage litmus
(week5_mllm_verifier_litmus.py) accepted 5/5 cases including 2 deliberate
mismatches. This probe characterises WHY, so the finding is evidence-based
and not a guess -- is it (a) perception (model can't see the object / grid),
(b) a montage artefact, or (c) the 0.5B model will not emit accept:false in
the {accept,reason} instruction-following task?

Run with the mllm venv:
    envs/mllm/bin/python experiments/week5_verifier_discrimination_probe.py

Result (see results/experiments/week5_verifier_litmus/20260829-discrimination_probe.txt):
perception is fine (A/C blocks: names "Chair"/"Vase", reads the 6-cell grid,
forced yes/no comparisons all correct); the {accept,reason} head is what
fails -- it only rejects the absurd "purple elephant", rubber-stamps the
plausible "red ceramic vase" vs a chair, and its reason field is boilerplate
or word-salad. Montage is NOT the cause. Do not "fix" by prompt engineering
here -- this is a backbone-capacity finding for sign-off (stop rule)."""
import os, torch
from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MID = os.path.join(ROOT, "third_party", "llava-onevision-qwen2-0.5b-ov-hf")
VASE = os.path.join(ROOT, "results/baseline/20260828-224927-triposr-prompt/renders")
CHAIR = os.path.join(ROOT, "results/baseline/20260828-224046-triposr-a-chair/renders")


def montage(rd, cols=3, rows=2):
    fs = sorted(f for f in os.listdir(rd) if f.endswith(".png"))[:6]
    cs = [Image.open(os.path.join(rd, f)).convert("RGB") for f in fs]
    w, h = cs[0].size
    m = Image.new("RGB", (cols * w, rows * h), (255, 255, 255))
    for i, c in enumerate(cs):
        m.paste(c, ((i % cols) * w, (i // cols) * h))
    return m


proc = AutoProcessor.from_pretrained(MID)
model = LlavaOnevisionForConditionalGeneration.from_pretrained(
    MID, dtype=torch.float16).to("cuda")
model.eval()

chair_m = montage(CHAIR)
vase_m = montage(VASE)
chair_1 = Image.open(os.path.join(CHAIR, "view_00.png")).convert("RGB")
vase_1 = Image.open(os.path.join(VASE, "view_00.png")).convert("RGB")

SYS_JUDGE = (
    "You are a strict visual inspector. Given a user's request and rendered "
    "views of a generated 3D mesh, decide if the mesh matches the request. "
    'Reply with one line of JSON: {"accept": true/false, "reason": "..."}.'
)


def ask(img, sysmsg, usermsg, tag, mnt=24):
    conv = []
    if sysmsg:
        conv.append({"role": "system",
                     "content": [{"type": "text", "text": sysmsg}]})
    conv.append({"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": usermsg}]})
    txt = proc.apply_chat_template(conv, add_generation_prompt=True)
    enc = proc(images=[img], text=txt, return_tensors="pt").to("cuda", torch.float16)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=mnt, do_sample=False, num_beams=1)
    dec = proc.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    print(f"\n--- {tag}\n{dec}")


# (a) PERCEPTION -- can it name the object? (no judgement asked)
ask(chair_m, None, "What single object is shown in this image? Answer in one or two words.", "A1 chair-montage: name the object", 12)
ask(chair_1, None, "What single object is shown in this image? Answer in one or two words.", "A2 chair-1view: name the object", 12)
ask(vase_m, None, "What single object is shown in this image? Answer in one or two words.", "A3 vase-montage: name the object", 12)
ask(chair_m, None, "How many separate rendered views are tiled in this image?", "A4 chair-montage: count grid cells", 12)

# (b) can it EVER say accept:false? blatant mismatch, montage + single
ask(chair_m, SYS_JUDGE, "User's request: \"a purple elephant\". Does the mesh match? JSON only.", "B1 'purple elephant' vs chair-montage", 40)
ask(chair_1, SYS_JUDGE, "User's request: \"a purple elephant\". Does the mesh match? JSON only.", "B2 'purple elephant' vs chair-1view", 40)
ask(chair_m, SYS_JUDGE, "User's request: \"a red ceramic vase\". Does the mesh match? JSON only.", "B3 'red ceramic vase' vs chair-montage", 40)
ask(chair_1, SYS_JUDGE, "User's request: \"a red ceramic vase\". Does the mesh match? JSON only.", "B4 'red ceramic vase' vs chair-1view", 40)

# (c) forced-choice, no JSON wrapper -- does the wrapper suppress 'no'?
ask(chair_1, None, "The user asked for 'a red ceramic vase'. Is this object a red ceramic vase? Answer strictly yes or no.", "C1 forced yes/no: vase? (chair-1view)", 8)
ask(vase_1, None, "The user asked for 'a wooden chair'. Is this object a wooden chair? Answer strictly yes or no.", "C2 forced yes/no: chair? (vase-1view)", 8)
ask(chair_1, None, "The user asked for 'a wooden chair'. Is this object a wooden chair? Answer strictly yes or no.", "C3 forced yes/no: chair? (chair-1view, true)", 8)

print(f"\nVRAM reserved peak {torch.cuda.max_memory_reserved()/1024**2:.0f} MiB")
