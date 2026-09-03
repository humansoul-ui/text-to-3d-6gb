"""Neutral-material multi-view MESH renderer (Task 19 -- NEW, additive).

WHY THIS EXISTS
---------------
Stage (5) `pipeline/render/render_views.py` renders TripoSR *triplane scene
codes* through TripoSR's in-process NeRF volume renderer. It cannot consume a
mesh. Hunyuan3D-2mini outputs a `.glb` mesh and no triplane, so for the week-7
geometry comparison we need a renderer that takes a mesh.

This module is that renderer. It renders ANY mesh (TripoSR `.obj` or
Hunyuan `.glb`) under:
  * the EXACT camera rig TripoSR's `TSR.render()` uses by default
    (so `view_XX.png` here is the same viewpoint as the NeRF `view_XX.png`), and
  * a fixed neutral grey Lambertian shading with a head-light -- vertex colours
    and glTF materials/textures are ignored entirely.
So a CLIP/ImageReward comparison over these renders measures geometry only.

It does NOT touch `render_views.py`, the NeRF path, or any Week-6 number.

NO OpenGL / EGL / GLX. Pure software z-buffer rasteriser in numpy. `trimesh`
is used only to LOAD meshes, never to render.

CAMERA (extracted verbatim from third_party/TripoSR, see the module constants
below and TASK 19 write-up):
  TSR.render() is called by render_views.py as
      model.render(scene_codes, n_views=N, return_type="pil")
  leaving every camera kwarg at its default:
      elevation_deg  = 0.0
      camera_distance = 1.9
      fovy_deg       = 40.0
      height = width = 256          (render_views.py passes no resolution)
  get_spherical_cameras() then places the cameras:
      azimuth_deg = torch.linspace(0, 360, n_views + 1)[:n_views]
                    -> N=6 -> [0, 60, 120, 180, 240, 300]
      camera_pos  = dist * [cos(el)cos(az), cos(el)sin(az), sin(el)]
                    right-handed, world +Z up, orbit in the world XY plane,
                    CCW seen from +Z, starting on the +X axis.
      up = +Z ; look-at = origin ; c2w cols = [right, up, -look] with
      right = normalize(look x up), look = normalize(center - camera_pos).
  We rebuild that rig here AND assert it reproduces get_spherical_cameras()'s
  own ray output (rays_o / rays_d) to < 1e-4; mismatch => hard stop.

NORMALISATION (identical for every mesh, both backbones):
  translate by -bbox_centre, then uniform scale = CANONICAL_HALF_EXTENT /
  max(half-extent over x,y,z), with CANONICAL_HALF_EXTENT = 0.5.
  Rationale: measured across the held-out TripoSR meshes, every object is
  already centred within ~0.05 of the origin with a max half-extent of
  0.44-0.55, i.e. TripoSR's own convention is "object centred in a +/-0.5
  box". This normalisation is therefore within ~10% of identity for a TripoSR
  mesh -- it reproduces the NeRF framing -- while pulling a Hunyuan mesh
  (Y-up, different scale) into the very same box so the shared fixed camera
  frames both identically.

UP-AXIS / HANDEDNESS:
  .obj  -> assumed TripoSR Z-up, right-handed. No transform.
  .glb  -> assumed glTF Y-up, right-handed (confirmed on the Hunyuan sample
           .glb files on disk: vertical axis is Y; trimesh applies no axis
           conversion on load). Converted to Z-up by Rx(+90deg):
           (x, y, z) -> (x, -z, y)   (proper rotation, handedness preserved).
  Shading uses |n . L| so triangle winding differences between the two
  backbones do not matter. Chirality of the Y->Z mapping for the *current*
  Hunyuan pipeline output is not validated here (no Hunyuan run in this task).

CLI:
  --mesh        (required)  path to .obj or .glb
  --output-dir  (required)
  --n-views     int, default 6
  --resolution  int, default 256   (output is this, square, RGB)

Output: <output-dir>/view_00.png .. view_{n-1}.png  -- same names/layout as
the NeRF renderer, so downstream tooling can point at either directory.
"""

import argparse
import math
import os
import sys
import time

import numpy as np
from PIL import Image

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TRIPOSR_DIR = os.path.join(PROJECT_ROOT, "third_party", "TripoSR")

# ---- camera rig: TSR.render() defaults, verbatim from tsr/system.py ----------
ELEVATION_DEG = 0.0
CAMERA_DISTANCE = 1.9
FOVY_DEG = 40.0

# ---- normalisation ---------------------------------------------------------
CANONICAL_HALF_EXTENT = 0.5

# ---- shading -------------------------------------------------------------
SUPERSAMPLE = 2
ALBEDO_GREY = 0.78          # neutral mid-grey
AMBIENT = 0.18              # floor so unlit faces are not pure black
BG_VALUE = 255             # fixed white background
NEAR_EPS = 1e-4


# =========================================================================
# mesh loading
# =========================================================================
def load_mesh(path):
    """Return (vertices Nx3 float64 in a Z-up frame, faces Mx3 int, info dict).

    trimesh is used for LOADING ONLY. Scenes are concatenated. Vertex colours,
    glTF materials and textures are discarded.
    """
    import trimesh

    ext = os.path.splitext(path)[1].lower()
    if ext not in (".obj", ".glb", ".gltf"):
        raise SystemExit(f"[render_mesh_views] unsupported mesh extension: {ext!r} "
                         f"(want .obj or .glb)")

    raw = trimesh.load(path, process=False)          # may be Scene or Trimesh
    n_geom = 1
    if isinstance(raw, trimesh.Scene):
        if len(raw.geometry) == 0:
            raise SystemExit(f"[render_mesh_views] {path}: empty scene, no geometry")
        n_geom = len(raw.geometry)
        parts = []
        for name, geom in raw.geometry.items():
            g = geom.copy()
            try:
                T = raw.graph.get(name)[0]
            except Exception:
                T = np.eye(4)
            g.apply_transform(T)
            parts.append(g)
        mesh = trimesh.util.concatenate(parts)
    else:
        mesh = raw

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if verts.ndim != 2 or verts.shape[1] != 3 or len(faces) == 0:
        raise SystemExit(f"[render_mesh_views] {path}: degenerate mesh "
                         f"(verts {verts.shape}, faces {faces.shape})")

    # ---- up-axis / handedness ------------------------------------------
    if ext == ".obj":
        # TripoSR's MarchingCubeHelper.forward (third_party/TripoSR/tsr/models/
        # isosurface.py) stores mesh vertices as `v_pos[..., [2, 1, 0]]` -- axes
        # 0 and 2 are SWAPPED relative to the density grid, which IS the world
        # frame get_spherical_cameras() / TSR.render() orbit in. So the raw .obj
        # is in a (world_Z, world_Y, world_X) frame. Applying [2, 1, 0] again
        # undoes it (the permutation is its own inverse) and puts the mesh back
        # in the NeRF world frame. Verified empirically: with this swap, every
        # view_XX of all three validation meshes (wall clock, candle holder,
        # the asymmetric pipe wrench) shows the same side, same in-plane
        # orientation, and same chirality as the NeRF view_XX -- and the "tall
        # glass candle holder" comes out tall along +Z. Winding: if this ends up
        # inward it is harmless -- shading is |n . L| (two-sided) and visibility
        # does not depend on winding (no back-face cull).
        verts = verts[:, [2, 1, 0]]
        convention = "OBJ -> TripoSR isosurface frame; axes [2,1,0]-swapped back into the NeRF world frame"
    else:
        # Hunyuan3D-2mini .glb is emitted in the standard glTF / image-conditioning
        # frame: +Y up, +Z = the conditioning-image view direction (object front
        # faces +Z toward the camera), +X = image-right. TripoSR's NeRF world
        # frame G (Task 19) is: object front = +X, up = +Z, right = +Y.
        # The map H -> G is the axis permutation (hx, hy, hz) -> (hz, hx, hy),
        # i.e. verts[:, [2, 0, 1]]. It is a cyclic permutation -> det = +1, a
        # PROPER rotation (no mirror; = Rz(+90deg) . Rx(+90deg)).
        # Verified empirically on items 1/3/18 (Task 20): with the earlier
        # up-axis-only Rx(+90deg) the Hunyuan renders were correctly upright but
        # carried a constant -90deg azimuth offset (wall-clock dial faced az 270,
        # not az 0; wrench long axis along X, not Y). [2, 0, 1] removes exactly
        # that offset and lands Hunyuan view_00 on the same side as TripoSR
        # view_00, while keeping up-axis and handedness correct.
        verts = verts[:, [2, 0, 1]]
        convention = "GLB/GLTF -> glTF (Y-up, front +Z) permuted [2,0,1] into the NeRF world frame (front +X, up +Z)"

    info = {
        "n_geom": n_geom,
        "raw_bounds_lo": np.round(verts.min(0), 4).tolist(),
        "raw_bounds_hi": np.round(verts.max(0), 4).tolist(),
        "convention": convention,
        "n_verts": len(verts),
        "n_faces": len(faces),
    }
    return verts, faces, info


def normalise(verts):
    """Centre on the bbox centre, uniform-scale to CANONICAL_HALF_EXTENT."""
    lo = verts.min(0)
    hi = verts.max(0)
    centre = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo)
    max_half = float(half.max())
    if max_half < 1e-9:
        raise SystemExit("[render_mesh_views] mesh has zero extent")
    scale = CANONICAL_HALF_EXTENT / max_half
    out = (verts - centre) * scale
    return out, {"centre": np.round(centre, 5).tolist(),
                 "max_half_extent": round(max_half, 5),
                 "scale_applied": round(scale, 5)}


# =========================================================================
# camera rig
# =========================================================================
def build_cameras(n_views, res):
    """Rebuild TSR.render()'s default rig and VALIDATE it against
    tsr.utils.get_spherical_cameras (the source of truth).

    Returns list of dicts: {cam_pos(3), R_wc(3x3), focal_px, azimuth_deg}.
    R_wc maps world -> camera (camera looks down -Z_cam, +X_cam right,
    +Y_cam up), matching get_ray_directions().
    """
    sys.path.insert(0, TRIPOSR_DIR)
    import torch  # noqa: F401  (tsr.utils imports torch)
    from tsr.utils import get_spherical_cameras

    # ground truth rays at the render resolution
    rays_o_t, rays_d_t = get_spherical_cameras(
        n_views, ELEVATION_DEG, CAMERA_DISTANCE, FOVY_DEG, res, res
    )
    rays_o = rays_o_t.detach().cpu().numpy()          # (n, res, res, 3)
    rays_d = rays_d_t.detach().cpu().numpy()

    azimuth_deg = np.linspace(0.0, 360.0, n_views + 1)[:n_views]
    elev = math.radians(ELEVATION_DEG)
    fovy = math.radians(FOVY_DEG)
    focal_px = 0.5 * res / math.tan(0.5 * fovy)
    cx = cy = res / 2.0

    cams = []
    max_err = 0.0
    for i, az_deg in enumerate(azimuth_deg):
        az = math.radians(az_deg)
        cam_pos = CAMERA_DISTANCE * np.array(
            [math.cos(elev) * math.cos(az),
             math.cos(elev) * math.sin(az),
             math.sin(elev)]
        )
        up0 = np.array([0.0, 0.0, 1.0])
        look = -cam_pos / np.linalg.norm(cam_pos)             # toward origin
        right = np.cross(look, up0)
        right /= np.linalg.norm(right)
        up = np.cross(right, look)
        up /= np.linalg.norm(up)
        # c2w rotation columns = [right, up, -look]  (TripoSR convention)
        R_cw = np.stack([right, up, -look], axis=1)           # camera -> world
        R_wc = R_cw.T                                         # world -> camera

        # ---- validate against get_spherical_cameras --------------------
        err_o = np.abs(rays_o[i] - cam_pos[None, None, :]).max()
        # reconstruct this rig's ray directions the same way tsr.utils does
        jj, ii = np.meshgrid(np.arange(res), np.arange(res), indexing="ij")
        d_cam = np.stack([(ii + 0.5 - cx) / focal_px,
                          -(jj + 0.5 - cy) / focal_px,
                          -np.ones_like(ii, dtype=np.float64)], axis=-1)
        d_cam /= np.linalg.norm(d_cam, axis=-1, keepdims=True)
        d_world = d_cam @ R_cw.T
        d_world /= np.linalg.norm(d_world, axis=-1, keepdims=True)
        err_d = np.abs(d_world - rays_d[i]).max()
        max_err = max(max_err, float(err_o), float(err_d))

        cams.append({"cam_pos": cam_pos, "R_wc": R_wc,
                     "focal_px": focal_px, "azimuth_deg": float(az_deg)})

    if max_err > 1e-4:
        raise SystemExit(
            "[render_mesh_views] CAMERA VALIDATION FAILED: rebuilt rig differs "
            f"from tsr.utils.get_spherical_cameras by {max_err:.2e} (> 1e-4). "
            "Refusing to render with an unverified camera. Inspect "
            "third_party/TripoSR/tsr/utils.py get_spherical_cameras / "
            "tsr/system.py TSR.render."
        )
    return cams, {"azimuth_deg": [round(a, 3) for a in azimuth_deg.tolist()],
                  "elevation_deg": ELEVATION_DEG,
                  "camera_distance": CAMERA_DISTANCE,
                  "fovy_deg": FOVY_DEG,
                  "focal_px_at_res": round(focal_px, 4),
                  "max_ray_err_vs_get_spherical_cameras": max_err}


# =========================================================================
# software z-buffer rasteriser (flat neutral shading, head-light)
# =========================================================================
def render_view(verts, faces, cam, res_hi):
    """Return an (res_hi, res_hi) float32 grey image in [0,1] (bg = 1.0)."""
    cam_pos = cam["cam_pos"]
    R_wc = cam["R_wc"]
    # focal scales linearly with resolution; cam["focal_px"] was for the output
    # resolution, so recompute for the supersampled raster.
    f = 0.5 * res_hi / math.tan(0.5 * math.radians(FOVY_DEG))
    cx = cy = res_hi / 2.0

    # world -> camera
    vc = (verts - cam_pos[None, :]) @ R_wc.T            # (N,3), looks down -Z
    Z = vc[:, 2]
    depth = -Z                                          # >0 in front of camera
    with np.errstate(divide="ignore", invalid="ignore"):
        col = cx - 0.5 + f * vc[:, 0] / depth
        row = cy - 0.5 - f * vc[:, 1] / depth
    scr = np.stack([col, row], axis=1)                  # (N,2) pixel coords

    # face-level arrays
    fv = faces
    d0, d1, d2 = depth[fv[:, 0]], depth[fv[:, 1]], depth[fv[:, 2]]
    valid = (d0 > NEAR_EPS) & (d1 > NEAR_EPS) & (d2 > NEAR_EPS)

    # flat face normals in WORLD space (geometry only; stored normals ignored)
    p0 = verts[fv[:, 0]]
    e1 = verts[fv[:, 1]] - p0
    e2 = verts[fv[:, 2]] - p0
    fn = np.cross(e1, e2)
    fnl = np.linalg.norm(fn, axis=1)
    valid &= fnl > 1e-14
    fn = fn / np.where(fnl[:, None] == 0, 1.0, fnl[:, None])
    # head-light: light co-located with camera. L = dir from face centroid to cam.
    centroid = (verts[fv[:, 0]] + verts[fv[:, 1]] + verts[fv[:, 2]]) / 3.0
    L = cam_pos[None, :] - centroid
    L = L / np.linalg.norm(L, axis=1, keepdims=True)
    ndl = np.abs(np.sum(fn * L, axis=1))               # two-sided
    shade = AMBIENT + (1.0 - AMBIENT) * ndl
    shade = np.clip(shade * ALBEDO_GREY, 0.0, 1.0)

    img = np.ones((res_hi, res_hi), dtype=np.float32)  # white bg
    zbuf = np.full((res_hi, res_hi), np.inf, dtype=np.float64)

    ax, ay = scr[fv[:, 0], 0], scr[fv[:, 0], 1]
    bx, by = scr[fv[:, 1], 0], scr[fv[:, 1], 1]
    cx_, cy_ = scr[fv[:, 2], 0], scr[fv[:, 2], 1]

    # integer screen bbox per face + on-screen / non-degenerate cull (vectorised)
    lo_x = np.floor(np.minimum(np.minimum(ax, bx), cx_)).astype(np.int64)
    hi_x = np.ceil(np.maximum(np.maximum(ax, bx), cx_)).astype(np.int64)
    lo_y = np.floor(np.minimum(np.minimum(ay, by), cy_)).astype(np.int64)
    hi_y = np.ceil(np.maximum(np.maximum(ay, by), cy_)).astype(np.int64)
    denom = (by - cy_) * (ax - cx_) + (cx_ - bx) * (ay - cy_)
    onscreen = (valid & (hi_x >= 0) & (lo_x < res_hi) & (hi_y >= 0)
                & (lo_y < res_hi) & (np.abs(denom) > 1e-12))
    lo_x = np.clip(lo_x, 0, res_hi - 1); hi_x = np.clip(hi_x, 0, res_hi - 1)
    lo_y = np.clip(lo_y, 0, res_hi - 1); hi_y = np.clip(hi_y, 0, res_hi - 1)

    idx = np.nonzero(onscreen)[0]
    for k in idx:
        x0, x1, y0, y1 = lo_x[k], hi_x[k], lo_y[k], hi_y[k]
        if x1 < x0 or y1 < y0:
            continue
        cxk, cyk, dn = cx_[k], cy_[k], denom[k]
        gx = (np.arange(x0, x1 + 1) + 0.5)[None, :]
        gy = (np.arange(y0, y1 + 1) + 0.5)[:, None]
        w0 = ((by[k] - cyk) * (gx - cxk) + (cxk - bx[k]) * (gy - cyk)) / dn
        w1 = ((cyk - ay[k]) * (gx - cxk) + (ax[k] - cxk) * (gy - cyk)) / dn
        w2 = 1.0 - w0 - w1
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not inside.any():
            continue
        pd = w0 * d0[k] + w1 * d1[k] + w2 * d2[k]      # linear screen-space depth
        subz = zbuf[y0:y1 + 1, x0:x1 + 1]
        closer = inside & (pd < subz)
        if closer.any():
            subz[closer] = pd[closer]
            img[y0:y1 + 1, x0:x1 + 1][closer] = shade[k]

    return img


def box_downsample(img_hi, factor):
    if factor == 1:
        return img_hi
    h = img_hi.shape[0] // factor
    return img_hi[:h * factor, :h * factor].reshape(h, factor, h, factor).mean(axis=(1, 3))


# =========================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mesh", required=True, help="path to .obj or .glb")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--n-views", type=int, default=6)
    ap.add_argument("--resolution", type=int, default=256)
    args = ap.parse_args()

    if args.n_views < 1:
        raise SystemExit("--n-views must be >= 1")
    if args.resolution < 8:
        raise SystemExit("--resolution too small")
    if not os.path.isfile(args.mesh):
        raise SystemExit(f"--mesh not found: {args.mesh}")

    os.makedirs(args.output_dir, exist_ok=True)
    t0 = time.time()

    verts, faces, load_info = load_mesh(args.mesh)
    verts, norm_info = normalise(verts)
    cams, cam_info = build_cameras(args.n_views, args.resolution)

    print(f"[MESH ] {args.mesh}")
    print(f"[MESH ] geometries={load_info['n_geom']} verts={load_info['n_verts']} "
          f"faces={load_info['n_faces']}")
    print(f"[MESH ] up-axis: {load_info['convention']}")
    print(f"[MESH ] pre-norm bounds lo={load_info['raw_bounds_lo']} "
          f"hi={load_info['raw_bounds_hi']}")
    print(f"[NORM ] centre={norm_info['centre']} max_half_extent="
          f"{norm_info['max_half_extent']} scale={norm_info['scale_applied']} "
          f"-> canonical half-extent {CANONICAL_HALF_EXTENT}")
    print(f"[CAM  ] elevation_deg={cam_info['elevation_deg']} "
          f"camera_distance={cam_info['camera_distance']} "
          f"fovy_deg={cam_info['fovy_deg']}")
    print(f"[CAM  ] azimuth_deg={cam_info['azimuth_deg']}")
    print(f"[CAM  ] focal_px@{args.resolution}={cam_info['focal_px_at_res']}  "
          f"max ray err vs get_spherical_cameras="
          f"{cam_info['max_ray_err_vs_get_spherical_cameras']:.2e}  (tol 1e-4)")

    res_hi = args.resolution * SUPERSAMPLE
    paths = []
    for i, cam in enumerate(cams):
        tv = time.time()
        hi = render_view(verts, faces, cam, res_hi)
        lo = box_downsample(hi, SUPERSAMPLE)
        rgb = np.repeat((np.clip(lo, 0, 1) * 255.0).astype(np.uint8)[:, :, None], 3, axis=2)
        p = os.path.join(args.output_dir, f"view_{i:02d}.png")
        Image.fromarray(rgb, mode="RGB").save(p)
        paths.append(p)
        cov = float((lo < 0.999).mean())
        print(f"[VIEW ] {i:02d} az={cam['azimuth_deg']:6.1f}deg  "
              f"coverage={cov:5.1%}  {time.time() - tv:4.1f}s  -> {os.path.basename(p)}")

    print(f"[TIME ] total_seconds={time.time() - t0:.1f}")
    print(f"[RENDER] n_views={args.n_views} resolution={args.resolution} "
          f"supersample={SUPERSAMPLE} saved={len(paths)}")
    print(f"renders_dir: {args.output_dir}")


if __name__ == "__main__":
    main()
