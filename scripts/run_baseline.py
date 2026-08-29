"""Baseline pipeline orchestrator -- no patches (no prompt refiner, no sparse
conditioning, no MLLM verifier). Chapter "Proposed Method" stages (2)->(5):

  (2) Text-to-Image   envs/sdturbo    pipeline/t2i/generate.py
  (3) Background mask  envs/mask       pipeline/mask/remove_bg.py
  (4) Image-to-3D      envs/triposr |  pipeline/i23d/generate.py
                       envs/hunyuan3d
  (5) Multi-view render envs/triposr   pipeline/render/render_views.py   (triposr only)

Each stage runs as its own subprocess under its own venv interpreter; data is
handed between stages only through files under results/baseline/<run_id>/.

This script is stdlib-only -- run it with any python3 from a fresh shell:

    python3 scripts/run_baseline.py --prompt "a red ceramic vase"

CLI:
    --prompt        (required)  raw user prompt
    --backbone      triposr (default) | hunyuan3d
    --seed          42 (default)
    --use-refiner   OFF by default. When OFF the run is byte-for-byte the week-2
                    baseline (raw --prompt goes straight into stage (2), no extra
                    subprocess, no extra files). When ON, stage (1) LLM Prompt
                    Refiner (Patch #3, envs/refiner, Qwen3-1.7B, greedy) rewrites
                    the prompt; both raw and refined text are saved in the run dir
                    and the refined sentence feeds stage (2).
    --use-sparse-cond  OFF by default. When OFF the run is byte-for-byte the week-2
                    baseline. When ON (triposr backbone only), stage (4) masks the
                    rembg background patch tokens out of the TripoSR decoder
                    cross-attention (Patch #2, Sparse Conditioning); threshold 0.1,
                    no extra files, no extra subprocess.
"""

import argparse
import datetime as _dt
import os
import re
import subprocess
import sys
import threading
import time

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

ENV_PY = {
    "refiner": os.path.join(PROJECT_ROOT, "envs", "refiner", "bin", "python"),
    "sdturbo": os.path.join(PROJECT_ROOT, "envs", "sdturbo", "bin", "python"),
    "mask": os.path.join(PROJECT_ROOT, "envs", "mask", "bin", "python"),
    "triposr": os.path.join(PROJECT_ROOT, "envs", "triposr", "bin", "python"),
    "hunyuan3d": os.path.join(PROJECT_ROOT, "envs", "hunyuan3d", "bin", "python"),
}


def _slug(text, n=40):
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s[:n] or "prompt"


class GpuSampler(threading.Thread):
    """Polls `nvidia-smi` for system-wide used VRAM (MiB) and keeps the max.

    Catches allocations the stage process does not self-report; complements the
    per-stage `[VRAM] peak_reserved_mb=` line (torch reserved bytes)."""

    def __init__(self, interval=0.25):
        super().__init__(daemon=True)
        self.interval = interval
        self.peak_mb = None
        self._stop_evt = threading.Event()

    _SMI = None

    @classmethod
    def _smi_bin(cls):
        if cls._SMI is None:
            import shutil
            cls._SMI = (shutil.which("nvidia-smi")
                        or ("/usr/lib/wsl/lib/nvidia-smi"
                            if os.path.exists("/usr/lib/wsl/lib/nvidia-smi") else "")
                        or "")
        return cls._SMI

    def _sample(self):
        smi = self._smi_bin()
        if not smi:
            return None
        try:
            out = subprocess.run(
                [smi, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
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


def run_stage(name, env_key, script_rel, script_args, log):
    py = ENV_PY[env_key]
    script = os.path.join(PROJECT_ROOT, script_rel)
    if not os.path.exists(py):
        raise SystemExit(f"[{name}] interpreter missing: {py}")
    cmd = [py, script] + script_args

    header = (
        f"\n{'=' * 78}\n"
        f"STAGE: {name}   env: {env_key}\n"
        f"CMD  : {' '.join(cmd)}\n"
        f"START: {_dt.datetime.now().isoformat(timespec='seconds')}\n"
        f"{'-' * 78}\n"
    )
    print(header.rstrip())
    log.write(header)
    log.flush()

    sampler = GpuSampler()
    sampler.start()
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True)
    dt = time.time() - t0
    sampler.stop()

    def _grab(prefix):
        for line in proc.stdout.splitlines():
            if line.startswith(prefix):
                try:
                    return float(line.split("=", 1)[1].split()[0])
                except ValueError:
                    return None
        return None

    reserved_mb = _grab("[VRAM] peak_reserved_mb=")
    alloc_mb = _grab("[VRAM] peak_allocated_mb=")

    footer = (
        f"{'-' * 78}\n"
        f"EXIT : {proc.returncode}\n"
        f"WALL : {dt:.1f}s\n"
        f"VRAM : stage torch peak  reserved={reserved_mb} MiB  allocated={alloc_mb} MiB\n"
        f"VRAM : nvidia-smi system peak={sampler.peak_mb} MiB\n"
    )
    # stdout/stderr go to the log verbatim once; console gets them once.
    log.write(proc.stdout)
    if proc.stderr.strip():
        log.write("--- stderr ---\n" + proc.stderr + "\n")
    log.write(footer)

    print(proc.stdout.rstrip())
    if proc.stderr.strip():
        print("--- stderr ---\n" + proc.stderr.rstrip(), file=sys.stderr)
    print(footer.rstrip())
    log.flush()

    if proc.returncode != 0:
        log.write(f"\nABORTED at stage {name}\n")
        log.close()
        raise SystemExit(f"[{name}] failed (exit {proc.returncode}) -- see log.")

    return {"wall_s": dt, "reserved_mb": reserved_mb, "alloc_mb": alloc_mb,
            "smi_peak_mb": sampler.peak_mb}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--backbone", choices=["triposr", "hunyuan3d"], default="triposr")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--use-refiner", action="store_true",
                    help="Enable stage (1) LLM Prompt Refiner (Patch #3). "
                         "Default OFF = week-2 baseline behaviour, unchanged.")
    ap.add_argument("--use-sparse-cond", action="store_true",
                    help="Enable Sparse Conditioning (Patch #2) in stage (4): mask "
                         "rembg background patch tokens out of the TripoSR decoder "
                         "cross-attention. triposr backbone only. Default OFF = "
                         "week-2 baseline behaviour, unchanged.")
    args = ap.parse_args()

    if args.use_sparse_cond and args.backbone != "triposr":
        raise SystemExit("--use-sparse-cond is only implemented for --backbone triposr.")

    ts = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_id = f"{ts}-{args.backbone}-{_slug(args.prompt)}"
    run_dir = os.path.join(PROJECT_ROOT, "results", "baseline", run_id)
    os.makedirs(run_dir, exist_ok=True)

    image_png = os.path.join(run_dir, "image.png")
    masked_png = os.path.join(run_dir, "image_masked.png")
    renders_dir = os.path.join(run_dir, "renders")
    log_path = os.path.join(run_dir, "log.txt")

    log = open(log_path, "w")
    log.write(
        f"baseline run\nrun_id : {run_id}\nprompt : {args.prompt}\n"
        f"backbone: {args.backbone}\nseed   : {args.seed}\n"
        f"use_refiner: {args.use_refiner}\n"
        f"use_sparse_cond: {args.use_sparse_cond}\n"
        f"started: {_dt.datetime.now().isoformat(timespec='seconds')}\n"
    )
    log.flush()

    summary = {}

    # ---- stage (1) LLM Prompt Refiner (Patch #3) -- opt-in -----------------
    # OFF (default): effective_prompt IS args.prompt, no subprocess, no files
    # written -> the run is byte-for-byte identical to the week-2 baseline.
    effective_prompt = args.prompt
    if args.use_refiner:
        refined_txt = os.path.join(run_dir, "prompt_refined.txt")
        with open(os.path.join(run_dir, "prompt_raw.txt"), "w", encoding="utf-8") as f:
            f.write(args.prompt + "\n")
        print("VRAM note: stage (1) refiner loads Qwen3-1.7B fp16 (~4.3-4.6GB peak, "
              "isolated). Not concurrent with SD-Turbo.")
        summary["refiner"] = run_stage(
            "refiner (1) prompt refinement", "refiner",
            "pipeline/prompt_refiner/refine.py",
            ["--prompt", args.prompt, "--output", refined_txt], log,
        )
        with open(refined_txt, encoding="utf-8") as f:
            effective_prompt = f.read().strip()
        banner = (f"[refiner] raw     : {args.prompt}\n"
                  f"[refiner] refined : {effective_prompt}\n")
        print(banner.rstrip())
        log.write("\n" + banner)
        log.flush()

    summary["t2i"] = run_stage(
        "t2i (2) text-to-image", "sdturbo", "pipeline/t2i/generate.py",
        ["--prompt", effective_prompt, "--output", image_png, "--seed", str(args.seed)], log,
    )
    summary["mask"] = run_stage(
        "mask (3) background removal", "mask", "pipeline/mask/remove_bg.py",
        ["--input", image_png, "--output", masked_png], log,
    )
    i23d_args = ["--input", masked_png, "--output-dir", run_dir,
                 "--backbone", args.backbone, "--seed", str(args.seed)]
    if args.use_sparse_cond:
        i23d_args.append("--use-sparse-cond")
    summary["i23d"] = run_stage(
        "i23d (4) image-to-3d", args.backbone, "pipeline/i23d/generate.py",
        i23d_args, log,
    )

    if args.backbone == "triposr":
        mesh_path = os.path.join(run_dir, "mesh.obj")
        summary["render"] = run_stage(
            "render (5) multi-view", "triposr", "pipeline/render/render_views.py",
            ["--scene-codes", os.path.join(run_dir, "scene_codes.pt"),
             "--output-dir", renders_dir, "--n-views", "6"], log,
        )
    else:
        mesh_path = os.path.join(run_dir, "mesh.glb")
        note = ("\nSTAGE: render (5) -- SKIPPED (backbone=hunyuan3d has no NeRF "
                "renderer; see CLAUDE.md Backbone Decision Rationale).\n")
        print(note.rstrip())
        log.write(note)

    def _mx(key):
        vals = [s[key] for s in summary.values() if s and s.get(key)]
        return max(vals) if vals else "n/a"

    tail = (
        f"\n{'=' * 78}\nDONE  : {_dt.datetime.now().isoformat(timespec='seconds')}\n"
        f"total wall: {sum(s['wall_s'] for s in summary.values() if s):.1f}s\n"
        f"peak VRAM across stages: torch reserved={_mx('reserved_mb')} MiB | "
        f"torch allocated={_mx('alloc_mb')} MiB | nvidia-smi system={_mx('smi_peak_mb')} MiB\n"
        f"(GTX 1660Ti capacity = 6144 MiB)\n"
        f"final mesh : {mesh_path}\n"
        f"renders dir: {renders_dir if args.backbone == 'triposr' else '(skipped)'}\n"
    )
    log.write(tail)
    log.close()

    print(tail.rstrip())
    print("\n" + "#" * 60)
    print(f"FINAL MESH : {mesh_path}")
    print(f"RENDERS DIR: {renders_dir if args.backbone == 'triposr' else '(skipped -- hunyuan3d)'}")
    print(f"LOG        : {log_path}")
    print("#" * 60)


if __name__ == "__main__":
    main()
