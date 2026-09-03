"""Hunyuan3D-2mini shape-only benchmark over held-out EN condition-3 items.

External quality reference for the week-7 image->3D comparison. Hunyuan3D-2mini
is NOT part of the pipeline; this script only produces `.glb` meshes so the
Task-19 neutral mesh renderer can render them alongside the TripoSR meshes.

Designed for the full 20-item held-out set; `--items` selects which to run.
Task 20 runs only 1,3,18 (the Task-19 validation items).

FROZEN PROTOCOL (do not tune):
  * Input  : results/baseline/<run_id>/image_masked.png  -- the RGBA rembg
             output of the EN condition-3 run for that item. NOT image.png,
             NOT i23d_input.png (that is a TripoSR grey composite).
  * Background removal: Hunyuan's own BackgroundRemover is NEVER constructed or
    called. Hunyuan3DDiTFlowMatchingPipeline.__call__ does not auto-run rembg --
    its only preprocessing is ImageProcessorV2 (recenter using the input alpha +
    white composite + resize 512, border_ratio 0.15). Passing the RGBA
    image_masked.png means both backbones see the identical rembg foreground.
  * Stock defaults: pipeline(image=..., generator=...) with NOTHING else set.
    Observed defaults are logged per run (num_inference_steps, guidance_scale,
    octree_resolution, num_chunks, box_v, mc_level).
  * Seed 42, one sample per item, no reruns for aesthetics. Hunyuan is
    generative (flow matching); TripoSR is feed-forward -- a protocol asymmetry,
    stated not engineered away.
  * fp16 on the local GTX 1660Ti (from_pretrained default dtype=torch.float16),
    full GPU (no cpu offload).

RESUMABLE: `<out-dir>/runs.tsv` is appended after each item. Columns:
  item  run_id_source  status  glb_path  wall_s  vram_peak_mib
Re-running skips items whose LAST recorded status is `ok` and whose glb exists;
everything else (missing / fail / partial) is retried. Safe to kill mid-sweep.

Run under envs/hunyuan3d:
  envs/hunyuan3d/bin/python scripts/eval/hunyuan_benchmark.py --items 1,3,18 \
      --out-dir results/eval/hunyuan_benchmark/<ts>
"""

import argparse
import datetime as _dt
import os
import subprocess
import sys
import threading
import time
import traceback

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
HUNYUAN_DIR = os.path.join(PROJECT_ROOT, "third_party", "Hunyuan3D-2")
SWEEP_RUNS_TSV = os.path.join(
    PROJECT_ROOT, "results", "eval", "final_ablation_sweep", "20260831-095548", "runs.tsv"
)
BASELINE_DIR = os.path.join(PROJECT_ROOT, "results", "baseline")

HF_MODEL = "tencent/Hunyuan3D-2mini"
HF_SUBFOLDER = "hunyuan3d-dit-v2-mini"
SEED = 42

RUNS_TSV_COLS = ["item", "run_id_source", "status", "glb_path", "wall_s", "vram_peak_mib"]


# --------------------------------------------------------------------------
# GPU sampler -- same pattern as scripts/run_baseline.py
# --------------------------------------------------------------------------
class GpuSampler(threading.Thread):
    def __init__(self, interval=0.5):
        super().__init__(daemon=True)
        self.interval = interval
        self.peak_mb = None
        # NOTE: must not be `self._stop` -- that shadows threading.Thread._stop()
        # and makes .join() raise "TypeError: 'Event' object is not callable".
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
        self.join(timeout=3)


# --------------------------------------------------------------------------
def load_item_sources(items):
    """item number -> (run_id, image_masked.png path) from the held-out sweep's
    EN condition-3 rows. Fails loudly for a missing item / input."""
    if not os.path.isfile(SWEEP_RUNS_TSV):
        raise SystemExit(f"[hunyuan_benchmark] sweep runs.tsv not found: {SWEEP_RUNS_TSV}")
    by_item = {}
    with open(SWEEP_RUNS_TSV, encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 4:
                continue
            lang, it, cond, run_id = p[0], p[1], p[2], p[3]
            if lang == "en" and cond == "3":
                by_item[int(it)] = run_id            # last wins
    out = {}
    for it in items:
        if it not in by_item:
            raise SystemExit(f"[hunyuan_benchmark] item {it}: no EN cond-3 row in the sweep")
        run_id = by_item[it]
        img = os.path.join(BASELINE_DIR, run_id, "image_masked.png")
        if not os.path.isfile(img):
            raise SystemExit(f"[hunyuan_benchmark] item {it}: missing input {img}")
        out[it] = (run_id, img)
    return out


def read_state(runs_tsv):
    """last-status-wins per item."""
    state = {}
    if not os.path.isfile(runs_tsv):
        return state
    with open(runs_tsv, encoding="utf-8") as f:
        header = f.readline()
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 3:
                continue
            state[int(p[0])] = {"status": p[2], "glb_path": p[3] if len(p) > 3 else ""}
    return state


def append_run(runs_tsv, row):
    new = not os.path.isfile(runs_tsv)
    with open(runs_tsv, "a", encoding="utf-8") as f:
        if new:
            f.write("\t".join(RUNS_TSV_COLS) + "\n")
        f.write("\t".join(str(row[c]) for c in RUNS_TSV_COLS) + "\n")


# --------------------------------------------------------------------------
def run_one(pipeline, torch, Image, it, run_id, img_path, item_dir, call_defaults):
    os.makedirs(item_dir, exist_ok=True)
    glb_path = os.path.join(item_dir, "mesh.glb")
    log_path = os.path.join(item_dir, "log.txt")
    log = open(log_path, "w", encoding="utf-8")

    def w(s=""):
        print(s)
        log.write(s + "\n")
        log.flush()

    w(f"hunyuan3d benchmark -- item {it:02d}")
    w(f"run_id_source : {run_id}")
    w(f"input         : {img_path}  (RGBA rembg output, EN cond-3)")
    w(f"backbone      : {HF_MODEL} / {HF_SUBFOLDER}  (shape-only DiT, fp16)")
    w(f"seed          : {SEED}")
    w(f"bg removal    : Hunyuan BackgroundRemover NOT used (pipeline auto-runs "
      f"none; only ImageProcessorV2 recenter/resize)")
    w(f"stock call    : pipeline(image=<RGBA>, generator=manual_seed({SEED}))  "
      f"-- no other args")
    w("stock defaults observed (Hunyuan3DDiTFlowMatchingPipeline.__call__):")
    for k, v in call_defaults.items():
        w(f"    {k} = {v}")
    w(f"started       : {_dt.datetime.now().isoformat(timespec='seconds')}")
    w("-" * 78)

    image = Image.open(img_path).convert("RGBA")
    w(f"[INPUT] pil size={image.size} mode={image.mode}  "
      f"alpha range=({image.getextrema()[3][0]},{image.getextrema()[3][1]})")

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    sampler = GpuSampler()
    sampler.start()
    t0 = time.time()
    generator = torch.Generator(device="cuda").manual_seed(SEED)
    mesh = pipeline(image=image, generator=generator)[0]
    torch.cuda.synchronize()
    infer_s = time.time() - t0

    # capture + export BEFORE any teardown -- a monitor-thread hiccup must never
    # cost a ~40-min mesh.
    reserved = torch.cuda.max_memory_reserved() / 1024 ** 2
    allocated = torch.cuda.max_memory_allocated() / 1024 ** 2
    t_exp = time.time()
    mesh.export(glb_path)
    exp_s = time.time() - t_exp

    try:
        sampler.stop()
    except Exception as e:
        w(f"[WARN] gpu sampler stop failed (non-fatal): {e!r}")
    smi_peak = sampler.peak_mb

    try:
        import trimesh
        m = trimesh.load(glb_path, force="mesh", process=False)
        geo = (f"vertices={len(m.vertices)} faces={len(m.faces)} "
               f"watertight={m.is_watertight} "
               f"bounds_lo={[round(x, 4) for x in m.bounds[0]]} "
               f"bounds_hi={[round(x, 4) for x in m.bounds[1]]}")
    except Exception as e:
        geo = f"(trimesh reload failed: {e!r})"

    wall_s = infer_s + exp_s
    w("-" * 78)
    w(f"[TIME] inference_s={infer_s:.1f}")
    w(f"[TIME] export_s={exp_s:.1f}")
    w(f"[TIME] item_wall_s={wall_s:.1f}")
    w(f"[VRAM] torch peak_reserved_mib={reserved:.1f}")
    w(f"[VRAM] torch peak_allocated_mib={allocated:.1f}")
    w(f"[VRAM] nvidia-smi system peak_mib={smi_peak}")
    w(f"[MESH] {geo}")
    w(f"[MESH] glb_path={glb_path}  size_mb={os.path.getsize(glb_path) / 1e6:.1f}")
    w(f"finished      : {_dt.datetime.now().isoformat(timespec='seconds')}")
    log.close()

    return {"glb_path": glb_path, "wall_s": round(wall_s, 1),
            "vram_peak_mib": round(reserved, 1)}


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", required=True,
                    help="comma-separated held-out item numbers, e.g. 1,3,18")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    items = []
    for tok in args.items.split(","):
        tok = tok.strip()
        if tok:
            items.append(int(tok))
    if not items:
        raise SystemExit("[hunyuan_benchmark] --items parsed empty")

    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    runs_tsv = os.path.join(out_dir, "runs.tsv")

    sources = load_item_sources(items)
    state = read_state(runs_tsv)

    todo, skip = [], []
    for it in items:
        st = state.get(it)
        if st and st["status"] == "ok" and st["glb_path"] and os.path.isfile(st["glb_path"]):
            skip.append(it)
        else:
            todo.append(it)

    print(f"[hunyuan_benchmark] out-dir : {out_dir}")
    print(f"[hunyuan_benchmark] requested: {items}")
    print(f"[hunyuan_benchmark] skip(ok) : {skip}")
    print(f"[hunyuan_benchmark] to run   : {todo}")
    if not todo:
        print("[hunyuan_benchmark] nothing to do.")
        return

    sys.path.insert(0, HUNYUAN_DIR)
    os.environ.setdefault("HY3DGEN_DEBUG", "1")     # makes synchronize_timer log stage ms
    import inspect
    import torch
    from PIL import Image
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

    t_load = time.time()
    pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        HF_MODEL, subfolder=HF_SUBFOLDER
    )
    load_s = time.time() - t_load
    print(f"[hunyuan_benchmark] model loaded in {load_s:.1f}s  "
          f"(dtype={pipeline.dtype}, device={pipeline.device})")

    sig = inspect.signature(pipeline.__call__)
    call_defaults = {
        k: sig.parameters[k].default
        for k in ("num_inference_steps", "guidance_scale", "box_v",
                  "octree_resolution", "mc_level", "num_chunks", "mc_algo")
        if k in sig.parameters
    }
    print(f"[hunyuan_benchmark] stock __call__ defaults: {call_defaults}")

    for it in todo:
        run_id, img_path = sources[it]
        item_dir = os.path.join(out_dir, f"item{it:02d}")
        print(f"\n{'=' * 70}\n[hunyuan_benchmark] item {it:02d}  <-  {run_id}\n{'=' * 70}")
        row = {"item": it, "run_id_source": run_id, "status": "fail",
               "glb_path": "", "wall_s": "", "vram_peak_mib": ""}
        try:
            res = run_one(pipeline, torch, Image, it, run_id, img_path,
                          item_dir, call_defaults)
            row.update(status="ok", **res)
        except Exception:
            tb = traceback.format_exc()
            print(tb)
            err_log = os.path.join(item_dir, "error.txt")
            os.makedirs(item_dir, exist_ok=True)
            with open(err_log, "w", encoding="utf-8") as f:
                f.write(tb)
            row["glb_path"] = f"(fail: see {err_log})"
        finally:
            append_run(runs_tsv, row)
            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            except Exception:
                pass

    print(f"\n[hunyuan_benchmark] done. runs.tsv -> {runs_tsv}")
    with open(runs_tsv, encoding="utf-8") as f:
        print(f.read())


if __name__ == "__main__":
    main()
