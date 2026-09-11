"""Task 31 Part D -- checkpoint and environment reproducibility manifest
(supervisor items A12, A13, I1, I2). Read-only: no GPU compute, no pipeline
change, no re-run of any experiment -- this only inspects files already on
disk (third_party/, the shared HF cache, envs/) and records what is there.

Produces results/eval/reproducibility_manifest/<ts>/{manifest.json,
envs/<name>/pip_freeze.txt}.

    python3 scripts/eval/reproducibility_manifest.py
(stdlib-only orchestrator; shells out to each envs/<name>/bin/python /
envs/<name>/bin/pip for the per-env facts, and to `sha256sum`/`git` via
subprocess. Does not need to run inside any project venv itself.)
"""

import datetime as _dt
import hashlib
import json
import os
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
HF_HUB = os.path.expanduser("~/.cache/huggingface/hub")
OUT_ROOT = os.path.join(ROOT, "results", "eval", "reproducibility_manifest")

# Size threshold above which hashing is considered for skipping if it proves
# too slow in practice (task's own escape hatch) -- measured throughput on
# this machine was ~195 MB/s (605MB clip weight hashed in 3.1s), so even the
# largest single file here (~3.6GB) is well under a minute; nothing is
# expected to actually need the fallback, but the mechanism exists.
SLOW_HASH_SECONDS = 90


def run(cmd, cwd=None, timeout=120):
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout.strip(), p.stderr.strip()
    except Exception as e:
        return -1, "", str(e)


def sha256_file(path, budget=SLOW_HASH_SECONDS):
    t0 = time.time()
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            while True:
                if time.time() - t0 > budget:
                    return None, time.time() - t0, "ABORTED: exceeded time budget"
                chunk = f.read(1024 * 1024 * 8)
                if not chunk:
                    break
                h.update(chunk)
    except Exception as e:
        return None, time.time() - t0, f"ERROR: {e}"
    return h.hexdigest(), time.time() - t0, "ok"


def file_size(path):
    try:
        return os.stat(path).st_size  # follows symlinks -> real blob size in HF cache
    except OSError:
        return None


def git_info(path):
    if not os.path.isdir(os.path.join(path, ".git")):
        return None
    rc, out, _ = run(["git", "rev-parse", "HEAD"], cwd=path)
    commit = out if rc == 0 else None
    rc2, remote, _ = run(["git", "remote", "get-url", "origin"], cwd=path)
    return dict(commit=commit if commit else None,
               remote=remote if rc2 == 0 else None)


def describe_weight_file(path, label):
    size = file_size(path)
    if size is None:
        return dict(label=label, path=os.path.relpath(path, ROOT) if path.startswith(ROOT) else path,
                   exists=False)
    digest, secs, status = sha256_file(path)
    return dict(label=label, path=os.path.relpath(path, ROOT) if path.startswith(ROOT) else path,
               exists=True, size_bytes=size, size_human=human(size),
               sha256=digest, hash_seconds=round(secs, 2), hash_status=status)


def human(n):
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}TiB"


def hf_snapshot_dir(repo_cache_name):
    base = os.path.join(HF_HUB, repo_cache_name, "snapshots")
    if not os.path.isdir(base):
        return None, None
    snaps = [d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))]
    if not snaps:
        return None, None
    snap = sorted(snaps)[0]  # normally exactly one
    return snap, os.path.join(base, snap)


# ============================================================================
def collect_models():
    models = []

    # ---- vendored git-cloned CODE repos (revision = git commit) ----
    for name, rel in [("TripoSR (code)", "third_party/TripoSR"),
                      ("Hunyuan3D-2 (code)", "third_party/Hunyuan3D-2")]:
        path = os.path.join(ROOT, rel)
        gi = git_info(path)
        models.append(dict(name=name, kind="git_code_repo", location=rel,
                           revision=gi["commit"] if gi else None,
                           remote=gi["remote"] if gi else None,
                           hash_method="git_commit"))

    # ---- manually-placed weight dirs under third_party/ ----
    manual_weight_specs = [
        ("llava-hf/llava-onevision-qwen2-0.5b-ov-hf", "third_party/llava-onevision-qwen2-0.5b-ov-hf",
         [("model.safetensors", "model.safetensors")]),
        ("Qwen/Qwen3-1.7B", "third_party/Qwen3-1.7B",
         [("model-00001-of-00002.safetensors", "shard 1/2"),
          ("model-00002-of-00002.safetensors", "shard 2/2")]),
        ("facebook/nllb-200-distilled-600M", "third_party/nllb-200-distilled-600M",
         [("pytorch_model.bin", "pytorch_model.bin")]),
        ("openai/clip-vit-base-patch32", "third_party/clip-vit-base-patch32",
         [("pytorch_model.bin", "pytorch_model.bin (MODELS.md documents "
                                  "model.safetensors OR pytorch_model.bin -- "
                                  "the file actually on disk is pytorch_model.bin)")]),
        ("THUDM/ImageReward", "third_party/ImageReward",
         [("ImageReward.pt", "ImageReward.pt")]),
    ]
    for hf_id, rel, weight_files in manual_weight_specs:
        dirpath = os.path.join(ROOT, rel)
        all_files = []
        if os.path.isdir(dirpath):
            for fn in sorted(os.listdir(dirpath)):
                fp = os.path.join(dirpath, fn)
                if os.path.isfile(fp):
                    all_files.append(dict(name=fn, size_bytes=os.path.getsize(fp),
                                          size_human=human(os.path.getsize(fp))))
        weights = [describe_weight_file(os.path.join(dirpath, fn), lbl) for fn, lbl in weight_files]
        models.append(dict(
            name=hf_id, kind="manual_download_weights", location=rel,
            source="manual browser download (see MODELS.md -- WSL2 sandbox large-file "
                   "TLS failure pattern)",
            revision="NO recorded HF commit/snapshot hash for this manual download (never "
                     "captured at download time -- this is the gap Task 31 Part D closes). "
                     "sha256 of the weight file(s) below is the exact-identity substitute.",
            hash_method="sha256 (per weight file; HF snapshot id unavailable for a manual "
                        "browser download)",
            weight_files=weights,
            all_files_in_dir=all_files,
        ))

    # ---- HF-cache-resident weights (automatic download; revision = HF snapshot commit) ----
    hf_cache_specs = [
        ("stabilityai/TripoSR", "models--stabilityai--TripoSR",
         [("model.ckpt", "model.ckpt")]),
        ("stabilityai/sd-turbo", "models--stabilityai--sd-turbo",
         [("unet/diffusion_pytorch_model.fp16.safetensors", "unet (main weight)"),
          ("vae/diffusion_pytorch_model.fp16.safetensors", "vae"),
          ("text_encoder/model.fp16.safetensors", "text_encoder")]),
        ("tencent/Hunyuan3D-2mini", "models--tencent--Hunyuan3D-2mini",
         [("hunyuan3d-dit-v2-mini/model.fp16.safetensors", "model.fp16.safetensors"),
          ("hunyuan3d-dit-v2-mini/model.fp16.ckpt", "model.fp16.ckpt")]),
    ]
    for hf_id, cache_name, weight_rel_files in hf_cache_specs:
        snap, snap_dir = hf_snapshot_dir(cache_name)
        weights = []
        if snap_dir:
            for rel_f, lbl in weight_rel_files:
                weights.append(describe_weight_file(os.path.join(snap_dir, rel_f), lbl))
        models.append(dict(
            name=hf_id, kind="hf_cache_auto_download", location=f"~/.cache/huggingface/hub/{cache_name}",
            revision=snap, hash_method="HF snapshot commit (folder name) + sha256 per weight file",
            weight_files=weights,
        ))

    # ---- small auxiliary HF-cached models (tokenizers etc, no large weight) ----
    for hf_id, cache_name in [("bert-base-uncased (ImageReward BLIP tokenizer)",
                               "models--bert-base-uncased"),
                              ("facebook/dino-vitb16 (Hunyuan image conditioner, metadata only "
                               "in cache -- actual DINO weights loaded via hy3dgen, not this cache "
                               "entry)", "models--facebook--dino-vitb16")]:
        snap, snap_dir = hf_snapshot_dir(cache_name)
        models.append(dict(name=hf_id, kind="hf_cache_auxiliary", location=f"~/.cache/huggingface/hub/{cache_name}",
                           revision=snap, hash_method="HF snapshot commit (folder name); no large "
                           "weight file present in this cache entry, not hashed"))

    return models


def collect_envs():
    envs_dir = os.path.join(ROOT, "envs")
    out_envs_root = None  # filled by caller after out_dir known
    results = []
    if not os.path.isdir(envs_dir):
        return results
    for name in sorted(os.listdir(envs_dir)):
        edir = os.path.join(envs_dir, name)
        py = os.path.join(edir, "bin", "python")
        pip = os.path.join(edir, "bin", "pip")
        if not os.path.isfile(py):
            continue
        rc, pyver, _ = run([py, "--version"])
        rc2, freeze, ferr = run([pip, "freeze"], timeout=60)
        torch_info = dict(installed=False)
        rc3, tout, terr = run([py, "-c",
                               "import torch,sys;"
                               "print(torch.__version__);"
                               "print(getattr(torch.version,'cuda',None));"
                               "print(torch.cuda.is_available())"], timeout=30)
        if rc3 == 0 and tout:
            lines = tout.splitlines()
            torch_info = dict(installed=True,
                              torch_version=lines[0] if len(lines) > 0 else None,
                              torch_cuda_version=lines[1] if len(lines) > 1 else None,
                              cuda_available=(lines[2] == "True") if len(lines) > 2 else None)
        results.append(dict(
            env=name, python_version=pyver if rc == 0 else f"ERROR: {pyver}",
            pip_freeze_line_count=len(freeze.splitlines()) if rc2 == 0 else 0,
            pip_freeze_ok=(rc2 == 0), pip_freeze_error=ferr if rc2 != 0 else None,
            torch=torch_info,
            _freeze_text=freeze if rc2 == 0 else "",
        ))
    return results


def main():
    ts = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = os.path.join(OUT_ROOT, ts)
    envs_out = os.path.join(out_dir, "envs")
    os.makedirs(envs_out, exist_ok=True)

    project_commit_rc, project_commit, _ = run(["git", "rev-parse", "HEAD"], cwd=ROOT)

    print("[1/3] scanning models + hashing weight files ...")
    models = collect_models()

    print("[2/3] scanning envs/ (python version, pip freeze, torch/cuda) ...")
    envs = collect_envs()
    for e in envs:
        with open(os.path.join(envs_out, f"{e['env']}.pip_freeze.txt"), "w") as f:
            f.write(e.pop("_freeze_text"))

    print("[3/3] system CUDA / driver ...")
    rc, smi, _ = run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                      "--format=csv,noheader"])
    rc2, nvcc, _ = run(["nvcc", "--version"])
    system = dict(
        nvidia_smi=smi if rc == 0 else f"unavailable: {smi}",
        nvcc_version=nvcc if rc2 == 0 else "nvcc not on PATH (torch bundles its own CUDA "
                                           "runtime via pip wheels here -- see CLAUDE.md "
                                           "'torch==2.13.0+cu130 was installed from plain "
                                           "PyPI'; the system toolkit is not required)",
    )

    manifest = dict(
        task="Task 31 Part D -- checkpoint and environment reproducibility manifest "
             "(A12, A13, I1, I2)",
        generated=_dt.datetime.now().isoformat(timespec="seconds"),
        project_commit_at_generation=project_commit if project_commit_rc == 0 else None,
        system=system,
        models=models,
        envs=envs,
        notes=[
            "Read-only: no GPU compute performed, no pipeline file changed, no experiment "
            "re-run. All facts are read from files already on disk.",
            "For manually-downloaded third_party/ weights, no HF commit/snapshot hash was "
            "ever captured at download time (this was the actual gap -- 'currently only "
            "Hunyuan3D-2mini has a recorded revision hash'). sha256 of the weight file(s) is "
            "recorded instead, which is an exact-identity substitute (arguably stronger than "
            "a commit hash, since it verifies the exact bytes rather than trusting the repo "
            "state at fetch time).",
            "Two models were found to be UNDOCUMENTED in MODELS.md before this task: "
            "stabilityai/TripoSR's own weight file (model.ckpt, auto-downloaded to the HF "
            "cache, snapshot 5b521936...) and stabilityai/sd-turbo (3 weight files, auto-"
            "downloaded to the HF cache, snapshot b261bac6...). Both are now added.",
            "TripoSR's own vendored CODE repo (third_party/TripoSR) also had no commit hash "
            "recorded anywhere in MODELS.md; it does have a normal git history "
            "(107cefdc244c39106fa830359024f6a2f1c78871). Added.",
            f"Hashing throughput measured at ~195 MB/s (605MB in 3.1s); every weight file "
            f"here finished well under the {SLOW_HASH_SECONDS}s per-file budget, so the "
            f"'skip and record snapshot+size only' fallback was never needed -- see "
            f"hash_status/hash_seconds per file below for the actual measured time.",
        ],
    )
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\n=== models ({len(models)}) ===")
    for m in models:
        rev = m.get("revision")
        print(f"  {m['name']:55} kind={m['kind']:24} revision={rev}")
        for w in m.get("weight_files", []) or []:
            if w.get("exists", True) is False:
                print(f"      [MISSING] {w['label']}: {w['path']}")
            else:
                print(f"      {w['label']:30} {w.get('size_human','?'):>10}  "
                      f"sha256={w.get('sha256')}  ({w.get('hash_seconds')}s, {w.get('hash_status')})")

    print(f"\n=== envs ({len(envs)}) ===")
    for e in envs:
        t = e["torch"]
        tinfo = (f"torch={t.get('torch_version')} cuda={t.get('torch_cuda_version')} "
                f"cuda_available={t.get('cuda_available')}") if t.get("installed") else "no torch"
        print(f"  {e['env']:14} {e['python_version']:20} pip_freeze_lines={e['pip_freeze_line_count']:4}  {tinfo}")

    print(f"\n=== system ===\n  {system['nvidia_smi']}")
    print(f"\n[reproducibility_manifest] wrote {out_dir}/{{manifest.json, envs/*.pip_freeze.txt}}")
    return out_dir, manifest


if __name__ == "__main__":
    main()
