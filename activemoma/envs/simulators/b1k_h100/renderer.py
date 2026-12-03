"""nvdiffrast renderer for OmniGibson stages when Isaac runs without its RTX renderer.

Visual meshes, UVs and bound materials are read from the live USD stage. Meshes are grouped by their
rigid-body link, so a frame only re-transforms links whose pose changed. Output follows Replicator's
annotators: RGBA uint8, depth along -Z (``distance_to_image_plane``) and to the camera centre
(``distance_to_camera``), plus raw instance/semantic ids with ``idToLabels`` maps.

RGB has two shading modes, chosen with ACTIVEMOMA_NVD_SHADING:

* ``basic`` (default): ambient plus a two-sided headlight over bilinearly sampled diffuse textures. It does
  not reproduce RTX lighting: B1K's albedo textures come out without the scene lights' warmth or exposure.
* ``pbr``: the stage's own lights with cube shadow maps of fixed geometry, and the materials as their MDL
  defines them (see shading.py): V-Ray glossiness, metalness, reflection colour and IOR maps, its "normal"
  texture used as a bump map the way VRayBitmap_bump does, OmniPBR roughness / metallic / normal maps,
  emission; baked GI probes (gi.py), OmniGlass, a filmic tone map, ACTIVEMOMA_NVD_SUPERSAMPLE-times supersampling.
  Constants can be overridden with ACTIVEMOMA_NVD_SHADING_PARAMS='{"exposure": 0.004, ...}' or a path to such a
  JSON file. The material maps are preprocessed once into ACTIVEMOMA_NVD_TEXCACHE (default .b1k_h100/texcache).

Depth and segmentation are identical in both modes.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import glob
import hashlib
import json
import logging
import math
import os
import threading
import time
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

log = logging.getLogger(__name__)
log.setLevel(logging.INFO)  # OmniGibson lowers the root logger to WARNING; scene builds are worth a line

# B1K textures are baked UV atlases of up to 4096 px. Large surfaces keep more texels.
TEX_CAP, TEX_CAP_LARGE = 1024, 2048
LARGE_CATEGORIES = {"floors", "walls", "ceilings"}
AMBIENT = 0.6
NEAR, FAR = 0.01, 200.0  # rasterisation depth range in metres; metric depth is interpolated separately
DEFAULT_COLOR = (0.6, 0.6, 0.6)
BACKGROUND_RGB = (0.5, 0.5, 0.5)
COLOR_INPUTS = ("diffuse_color_constant", "diffuse_color", "base_color", "glass_color")
SUPPORTED_MODALITIES = {"rgb", "depth", "depth_linear", "seg_semantic", "seg_instance", "seg_instance_id"}

SHADING = os.environ.get("ACTIVEMOMA_NVD_SHADING", "basic").strip().lower()
# 2 costs ~4x the shading time (~100 vs ~25 ms per camera on an H100) for ~0.1 dB PSNR against RTX.
SUPERSAMPLE = max(1, int(os.environ.get("ACTIVEMOMA_NVD_SUPERSAMPLE", "1")))
AUX_TEX_SIZE = 512  # material maps other than diffuse, resampled to one square size
SHADOW_MAP_SIZE = 512
TEXCACHE = os.environ.get("ACTIVEMOMA_NVD_TEXCACHE", str(Path(__file__).resolve().parents[4] / ".b1k_h100" / "texcache"))
SRGB_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tga")  # 8-bit files that RTX's "auto" colour space decodes as sRGB
KIND_OTHER, KIND_VRAY, KIND_PBR, KIND_GLASS = 0, 1, 2, 3
LUMINANCE = (0.2126, 0.7152, 0.0722)
PROFILE = os.environ.get("ACTIVEMOMA_NVD_PROFILE", "") == "1"  # per-stage GPU timings in StageRenderer.stage_ms
CULL_LIGHTS = os.environ.get("ACTIVEMOMA_NVD_CULL_LIGHTS", "1") != "0"
CULL_SHARE = 0.01  # a light is shaded where it brings at least this share of a sampled point's light
FURNITURE_SIZE_M = 0.5  # movable objects at least this large cast baked shadows (see StageRenderer._build)
SHADOW_PROXY_CELL_M = 0.02  # vertex clustering of their shadow proxy (about a shadow-map texel at 2 m)
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")  # V-Ray IOR maps are EXR; read before cv2's first EXR load


class Mat(NamedTuple):
    """A bound material, reduced to what the renderer uses. Only the first four fields matter for ``basic``.
    Texture fields hold (path, decode_as_srgb)."""

    texture: str | None
    color: tuple
    tint: tuple
    add: float
    kind: int = KIND_OTHER
    rough_tex: tuple | None = None  # V-Ray: glossiness map; OmniPBR: roughness map
    rough: float = 0.5              # V-Ray: glossiness; OmniPBR: roughness
    metal_tex: tuple | None = None
    metal: float = 0.0
    bump_tex: tuple | None = None   # V-Ray: height map (its "normal" texture); OmniPBR: tangent-space normal map
    bump: float = 0.0               # V-Ray: bump factor; OmniPBR: bump_factor
    refl_tex: tuple | None = None   # V-Ray reflection colour
    refl: tuple = (0.0, 0.0, 0.0)
    ior_tex: tuple | None = None    # V-Ray Fresnel IOR (float EXR)
    ior: float = 1.6
    emission: tuple = (0.0, 0.0, 0.0)


def _triangulate(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fan-triangulate polygon faces. Returns (T, 3) face-corner indices and the face of each triangle."""
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    ntri = np.clip(counts - 2, 0, None)
    face = np.repeat(np.arange(len(counts)), ntri)
    k = np.arange(ntri.sum()) - np.repeat(np.cumsum(ntri) - ntri, ntri)
    s = starts[face]
    return np.stack([s, s + k + 1, s + k + 2], axis=1), face


# ------------------------------------------------------------------ material maps (pbr)

def _read_rgba(path: str) -> np.ndarray:
    """float32 (H, W, 4): 8/16-bit images scaled to [0, 1], float images as stored, alpha 1 when absent."""
    if path.lower().endswith((".exr", ".hdr")):
        import cv2

        a = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if a is None:
            raise OSError(f"cv2 cannot read {path}")
        a = a.astype(np.float32)
        if a.ndim == 2:
            a = a[..., None]
        if a.shape[2] >= 3:
            a = np.concatenate([a[..., 2::-1], a[..., 3:4]], axis=2) if a.shape[2] == 4 else a[..., 2::-1]
    else:
        from PIL import Image

        with Image.open(path) as im:
            if im.mode.startswith("I;16") or im.mode == "I":
                a = np.asarray(im, dtype=np.float32)[..., None] / 65535.0
            else:
                a = np.asarray(im.convert("RGBA"), dtype=np.float32) / 255.0
    if a.shape[2] == 1:
        a = np.repeat(a, 3, axis=2)
    if a.shape[2] == 3:
        a = np.concatenate([a, np.ones_like(a[..., :1])], axis=2)
    return a


def _area_resize(a: np.ndarray, size: int) -> np.ndarray:
    H, W, C = a.shape
    if H % size == 0 and W % size == 0:
        return a.reshape(size, H // size, size, W // size, C).mean(axis=(1, 3))
    t = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).permute(2, 0, 1)[None]
    mode = "area" if min(H, W) >= size else "bilinear"
    return F.interpolate(t, size=(size, size), mode=mode)[0].permute(1, 2, 0).numpy()


def _prep_map(path: str, srgb: bool, mode: str, size: int, premultiply: bool) -> np.ndarray:
    """(size, size, C) float16 material map, following how the MDL reads the texture.

    mono / color: decoded value (times alpha for V-Ray's VRayBitmap), averaged over RGB for mono; float: raw value;
    grad: the bump gradient of base::file_bump_texture, i.e. the RGB-average height's central difference over two
    texels at the source resolution, along u and v; normal: a tangent-space normal map's x and y.
    """
    a = _read_rgba(path)
    rgb, alpha = a[..., :3], a[..., 3:4]
    if mode == "normal":
        out = rgb[..., :2] * 2 - 1
    else:
        if srgb:
            rgb = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055).clip(min=0) ** 2.4)
        if mode == "grad":
            h = rgb.mean(axis=2)
            du = np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)  # h(u + 1 texel) - h(u - 1 texel)
            dv = np.roll(h, 1, axis=0) - np.roll(h, -1, axis=0)  # rows run top-down, v runs up
            out = np.stack([du, dv], axis=2)
        else:
            if premultiply:
                rgb = rgb * alpha
            out = rgb.mean(axis=2, keepdims=True) if mode in ("mono", "float") else rgb
    return _area_resize(out, size).astype(np.float16)


def _cached_map(job: tuple) -> np.ndarray | None:
    path, srgb, mode, size, premultiply = job
    try:
        st = os.stat(path)
        key = hashlib.sha1(f"v1|{path}|{st.st_mtime_ns}|{st.st_size}|{srgb}|{mode}|{size}|{premultiply}".encode())
        key = key.hexdigest()
        f = os.path.join(TEXCACHE, key[:2], key + ".npy")
        if os.path.isfile(f):
            try:
                return np.load(f)
            except Exception:  # noqa: BLE001 - a torn cache file is rebuilt below
                pass
        out = _prep_map(path, srgb, mode, size, premultiply)
        try:
            os.makedirs(os.path.dirname(f), exist_ok=True)
            tmp = f"{f}.{os.getpid()}.{threading.get_ident()}.tmp"
            with open(tmp, "wb") as fh:
                np.save(fh, out)
            os.replace(tmp, f)
        except OSError as exc:
            log.debug("cannot cache %s: %s", path, exc)
        return out
    except Exception as exc:  # noqa: BLE001 - a broken map falls back to the material's constants
        log.warning("cannot load material map %s: %s", path, exc)
        return None


class StageRenderer:
    """Process-wide renderer; rebuilt when the stage or its object set changes."""

    _instance: StageRenderer | None = None

    @classmethod
    def get(cls) -> StageRenderer:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self) -> None:
        import nvdiffrast.torch as dr

        from omnigibson.macros import gm

        self._dr = dr
        gpu = 0 if gm.GPU_ID is None else int(gm.GPU_ID)
        self.device = torch.device(f"cuda:{gpu}")
        self._glctx = dr.RasterizeCudaContext(device=self.device)
        self._stage_id = None
        self._sim = None
        self._dirty = True
        self._hold_sync = False  # see synced_once
        self._texture_cache: dict[str, np.ndarray] = {}
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=min(16, os.cpu_count() or 4))
        self.stage_ms: dict[str, float] = {}  # accumulated with ACTIVEMOMA_NVD_PROFILE=1, plus a "calls" count
        self._t = 0.0
        self.pbr = SHADING == "pbr"
        # Shadow maps rasterise many views per call; their own context keeps the cameras' buffers from being
        # reallocated every time the robot's shadows are re-rendered.
        self._shadow_glctx = dr.RasterizeCudaContext(device=self.device) if self.pbr else None
        if self.pbr:
            from activemoma.envs.simulators.b1k_h100.shading import ShadingParams

            spec = os.environ.get("ACTIVEMOMA_NVD_SHADING_PARAMS", "").strip()
            if spec and not spec.startswith("{"):
                with open(spec) as f:
                    spec = f.read()
            self.params = ShadingParams(**json.loads(spec or "{}"))

    def mark_dirty(self, *_args) -> None:
        self._dirty = True

    @contextlib.contextmanager
    def synced_once(self):
        """Render several cameras of one simulation state: the links' poses are read once on entry, not on every
        render() inside the block (_sync_links walks every link's USD transform, about 5 ms in a house, and was half
        the cost of a four-camera video frame)."""
        self._ensure_built()
        self._sync_links()
        self._hold_sync = True
        try:
            yield self
        finally:
            self._hold_sync = False

    def _tick(self, name: str = "") -> None:
        """With ACTIVEMOMA_NVD_PROFILE=1, add the GPU-synchronised time since the previous tick to stage ``name``."""
        if not PROFILE:
            return
        torch.cuda.synchronize(self.device)
        now = time.perf_counter()
        if name:
            self.stage_ms[name] = self.stage_ms.get(name, 0.0) + (now - self._t) * 1e3
        self._t = now

    # ------------------------------------------------------------------ build

    def _build(self) -> None:
        from pxr import Usd, UsdGeom, UsdPhysics

        import omnigibson as og

        t0 = time.time()
        stage = og.sim.stage
        xcache = UsdGeom.XformCache(Usd.TimeCode.Default())

        from omnigibson.utils.constants import semantic_class_name_to_id

        known_classes = semantic_class_name_to_id()
        owners = {}  # prim path -> (label for idToLabels, semantic class)
        # Fixed-base objects and large movable furniture cast the baked shadows (re-rendered only if one moves);
        # robots and small movable objects get shadow maps of their own, re-rendered whenever they move.
        caster_links: set[str] = set()
        dynamic_links: set[str] = set()
        from omnigibson.robots.robot_base import BaseRobot

        robot_types = (BaseRobot,) if self.pbr else ()
        # Links of movable objects other than robots, posed from PhysX in _sync_links (see there).
        physics_links: dict[str, Any] = {}
        for scene in og.sim.scenes:
            for obj in scene.objects:
                category = str(getattr(obj, "category", "") or "").lower()
                owners[obj.prim_path] = (obj.prim_path, category if category in known_classes else "unlabelled")
                if not isinstance(obj, BaseRobot) and not getattr(obj, "fixed_base", False):
                    for link_obj in getattr(obj, "links", {}).values():
                        physics_links[link_obj.prim_path] = link_obj
                if self.pbr:
                    obj_links = {link.prim_path for link in getattr(obj, "links", {}).values()}
                    if isinstance(obj, robot_types):
                        dynamic_links |= obj_links
                    elif getattr(obj, "fixed_base", False) or self._is_furniture(obj):
                        caster_links |= obj_links
                    else:
                        dynamic_links |= obj_links
        if og.sim.floor_plane is not None:
            owners[og.sim.floor_plane.prim_path] = (og.sim.floor_plane.prim_path, "background")

        link_of: dict[str, str | None] = {}

        def rigid_link(prim) -> str | None:
            path = prim.GetPath().pathString
            if path in link_of:
                return link_of[path]
            parent = prim.GetParent()
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                link = path
            elif parent and parent.GetPath().pathString != "/":
                link = rigid_link(parent)
            else:
                link = None
            link_of[path] = link
            return link

        def owner_of(path: str) -> tuple[str, str]:
            while path and path != "/":
                if path in owners:
                    return owners[path]
                path = path.rsplit("/", 1)[0]
            return "", "unlabelled"

        materials: dict[tuple, int] = {}
        mat_params: list[Mat] = []
        large_mats: set[int] = set()  # materials on floors/walls/ceilings
        inst_labels: dict[str, int] = {}
        sem_labels: dict[str, int] = {}
        records: dict[str | None, list] = {}  # link -> [(pos, uv, mat, inst, sem, path, pbr extras)]
        n_tris = 0

        rng = Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate))
        it = iter(rng)
        for prim in it:
            name = prim.GetName()
            if name == "collisions" or prim.IsA(UsdGeom.Camera):
                it.PruneChildren()
                continue
            if not prim.IsA(UsdGeom.Mesh):
                continue
            img = UsdGeom.Imageable(prim)
            if img.ComputeVisibility(Usd.TimeCode.Default()) == UsdGeom.Tokens.invisible:
                continue
            if img.ComputePurpose() not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render):
                continue
            mesh = UsdGeom.Mesh(prim)
            pts, counts, fvi = (mesh.GetPointsAttr().Get(), mesh.GetFaceVertexCountsAttr().Get(),
                                mesh.GetFaceVertexIndicesAttr().Get())
            if not pts or not counts or not fvi:
                continue
            pts = np.asarray(pts, dtype=np.float64)
            counts = np.asarray(counts, dtype=np.int64)
            fvi = np.asarray(fvi, dtype=np.int64)
            corners, face = _triangulate(counts)
            if len(corners) == 0:
                continue

            path = prim.GetPath().pathString
            link = rigid_link(prim)
            mesh_world = np.array(xcache.GetLocalToWorldTransform(prim))
            to_frame = mesh_world if link is None else mesh_world @ np.linalg.inv(
                np.array(xcache.GetLocalToWorldTransform(stage.GetPrimAtPath(link))))
            p = pts[fvi[corners]].reshape(-1, 3)
            p = p @ to_frame[:3, :3] + to_frame[3, :3]

            uv = self._corner_uvs(prim, corners, fvi, face)
            tri_mat = self._face_materials(prim, face, materials, mat_params)
            label, category = owner_of(path)
            if category in LARGE_CATEGORIES:
                large_mats.update(np.unique(tri_mat).tolist())
            inst = inst_labels.setdefault(label or path, len(inst_labels) + 2)
            sem = sem_labels.setdefault(category, len(sem_labels) + 2)
            extra = None
            if self.pbr:
                nrm = (self._corner_normals(mesh, pts, fvi, corners, face, self.params.subdiv_normals)
                       @ np.linalg.inv(to_frame[:3, :3]).T)
                nrm /= np.linalg.norm(nrm, axis=1, keepdims=True).clip(min=1e-12)
                extra = (nrm.astype(np.float32), self._corner_tangents(p, uv).astype(np.float32),
                         link is None or link in caster_links, link in dynamic_links)
            records.setdefault(link, []).append(
                (p.astype(np.float32), uv, tri_mat, np.full(len(corners), inst), np.full(len(corners), sem), path,
                 extra))
            n_tris += len(corners)

        if n_tris >= 2**24:
            log.warning("%d triangles exceed nvdiffrast's exact triangle-id range (2^24)", n_tris)

        # Static geometry first, then one contiguous vertex range per rigid link.
        links = [None] + sorted(k for k in records if k is not None)
        pos, uvs, mats, insts, sems, mesh_paths, link_ranges = [], [], [], [], [], [], []
        nrms, tans, casts, dyns = [], [], [], []
        v = 0
        for link in links:
            start = v
            for p, uv, m, ins, se, path, extra in records.get(link, []):
                pos.append(p), uvs.append(uv), mats.append(m), insts.append(ins), sems.append(se)
                mesh_paths.append((path, v // 3, (v + len(p)) // 3))
                if extra is not None:
                    nrms.append(extra[0]), tans.append(extra[1]), casts.append(np.full(len(m), extra[2]))
                    dyns.append(np.full(len(m), extra[3]))
                v += len(p)
            link_ranges.append((start, v))

        dev = self.device
        self._pos_local = torch.from_numpy(np.concatenate(pos)).to(dev)
        self._uv = torch.from_numpy(np.concatenate(uvs).astype(np.float32)).to(dev)
        self._tri = torch.arange(v, dtype=torch.int32, device=dev).reshape(-1, 3)
        self._tri_mat = torch.from_numpy(np.concatenate(mats).astype(np.int64)).to(dev)
        self._tri_inst = torch.from_numpy(np.concatenate(insts).astype(np.int64)).to(dev)
        self._tri_sem = torch.from_numpy(np.concatenate(sems).astype(np.int64)).to(dev)
        self._links = links
        self._link_ranges = link_ranges
        self._link_mats: list[np.ndarray | None] = [None] * len(links)
        # Per such link: its OmniGibson rigid prim and the scale in its USD transform (rows of the 3x3 part; the
        # vertices above are local to that scaled frame), so a PhysX pose can stand in for the USD transform.
        self._physics_links: dict[int, tuple[Any, np.ndarray]] = {}
        for i, link in enumerate(links):
            if link in physics_links:
                m = np.array(xcache.GetLocalToWorldTransform(stage.GetPrimAtPath(link)))
                self._physics_links[i] = (physics_links[link], np.linalg.norm(m[:3, :3], axis=1))
        self._world = self._pos_local.clone()
        self._inst_to_label = {i: label for label, i in inst_labels.items()}
        self._sem_to_class = {i: c for c, i in sem_labels.items()}
        self._mesh_paths = mesh_paths
        self._build_textures(mat_params, large_mats)
        if self.pbr:
            self._nrm_local = torch.from_numpy(np.concatenate(nrms)).to(dev)
            tb = torch.from_numpy(np.concatenate(tans)).to(dev)
            self._tan_local, self._bit_local = tb[:, 0:3].contiguous(), tb[:, 3:6].contiguous()
            # Per-vertex attributes interpolated for shading: world position, normal, tangent, bitangent, uv.
            self._attr = torch.cat([self._pos_local, self._nrm_local, self._tan_local, self._bit_local, self._uv], 1)
            glass = self._mat_kind[self._tri_mat] == KIND_GLASS
            caster = torch.from_numpy(np.concatenate(casts)).to(dev)
            self._opaque_ids = (~glass).nonzero()[:, 0]
            self._glass_ids = glass.nonzero()[:, 0]
            self._tri_opaque = self._tri[self._opaque_ids].contiguous()
            self._tri_glass = self._tri[self._glass_ids].contiguous()
            self._caster_ids = (caster & ~glass).nonzero()[:, 0]
            self._tri_caster = self._tri[self._caster_ids].contiguous()
            self._caster_link = [link is None or link in caster_links for link in links]
            dynamic = torch.from_numpy(np.concatenate(dyns)).to(dev)
            self._tri_dynamic = self._tri[(dynamic & ~glass).nonzero()[:, 0]].contiguous()
            self._dynamic_link = [link in dynamic_links for link in links]
            self._dyn_version, self._dyn_maps = 0, {}
            self._dyn_pose_at_version: dict[int, np.ndarray] = {}
            self._build_shadow_proxy(dynamic & ~glass)
            self._build_lights(stage)
            self._shadow_maps = None
            self._gi = None
            kinds = np.bincount([m.kind for m in mat_params], minlength=4).tolist()
            log.info("nvdiffrast pbr: materials other/vray/omnipbr/glass %s, %d baked and %d dynamic shadow-casting "
                     "triangles", kinds, len(self._tri_caster), len(self._tri_dynamic))
        self._stage_id = id(stage)
        self._hidden: dict[frozenset, dict] = {}  # see _without
        self._dirty = False
        log.info("nvdiffrast stage: %d meshes, %d triangles, %d rigid links, %d materials (%.1f s)",
                 len(mesh_paths), v // 3, len(links) - 1, len(mat_params), time.time() - t0)

    def _build_shadow_proxy(self, tri_mask: torch.Tensor) -> None:
        """Simplified copy of the dynamic casters (the robot is ~0.5 M triangles) for their shadow maps: vertices
        clustered on a SHADOW_PROXY_CELL_M grid in each link's frame, degenerate and duplicate triangles dropped."""
        dev = self.device
        verts, link_of_vert, tris, offset = [], [], [], 0
        tri_ids = tri_mask.nonzero()[:, 0]
        for i, (s, e) in enumerate(self._link_ranges):
            if not self._dynamic_link[i] or s == e:
                continue
            sel = tri_ids[(tri_ids * 3 >= s) & (tri_ids * 3 < e)]
            if not len(sel):
                continue
            corners = self._pos_local[(sel[:, None] * 3 + torch.arange(3, device=dev)).reshape(-1)]
            cells = torch.round(corners / SHADOW_PROXY_CELL_M).long()
            uniq, inv = torch.unique(cells, dim=0, return_inverse=True)
            t = inv.reshape(-1, 3)
            t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
            t = torch.unique(torch.sort(t, dim=1).values, dim=0)
            verts.append(uniq.float() * SHADOW_PROXY_CELL_M)
            link_of_vert.append(torch.full((len(uniq),), i, dtype=torch.long, device=dev))
            tris.append(t + offset)
            offset += len(uniq)
        if not verts:
            self._proxy = None
            return
        self._proxy = {"local": torch.cat(verts), "link": torch.cat(link_of_vert),
                       "tri": torch.cat(tris).int().contiguous()}
        log.info("nvdiffrast pbr: dynamic shadow proxy %d triangles (from %d)", len(self._proxy["tri"]),
                 int(tri_mask.sum()))

    def _proxy_world(self) -> torch.Tensor:
        """World positions of the shadow proxy's vertices under the current link poses."""
        mats = torch.from_numpy(np.stack([m if m is not None else np.eye(4) for m in self._link_mats]).astype(
            np.float32)).to(self.device)[self._proxy["link"]]
        return torch.einsum("vc,vck->vk", self._proxy["local"], mats[:, :3, :3]) + mats[:, 3, :3]

    @staticmethod
    def _is_furniture(obj) -> bool:
        """Large movable objects (chairs, tables) rarely move, so their shadows are baked with the scene's."""
        try:
            return max(float(x) for x in obj.aabb_extent) >= FURNITURE_SIZE_M
        except Exception:  # noqa: BLE001 - no extent: treat it as a small object
            return False

    @staticmethod
    def _corner_uvs(prim, corners: np.ndarray, fvi: np.ndarray, face: np.ndarray) -> np.ndarray:
        from pxr import UsdGeom

        out = np.zeros((corners.size, 2), dtype=np.float32)
        api = UsdGeom.PrimvarsAPI(prim)
        pv = None
        for name in ("st", "st0", "uv", "UVMap"):
            cand = api.GetPrimvar(name)
            if cand and cand.IsDefined() and cand.HasValue():
                pv = cand
                break
        if pv is None:
            return out
        vals = pv.ComputeFlattened()
        if vals is None or len(vals) == 0:
            return out
        vals = np.asarray(vals, dtype=np.float32).reshape(-1, 2)
        interp = pv.GetInterpolation()
        try:
            if interp == UsdGeom.Tokens.faceVarying:
                out = vals[corners].reshape(-1, 2)
            elif interp in (UsdGeom.Tokens.vertex, UsdGeom.Tokens.varying):
                out = vals[fvi[corners]].reshape(-1, 2)
            elif interp == UsdGeom.Tokens.uniform:
                out = np.repeat(vals[face], 3, axis=0)
            else:
                out = np.broadcast_to(vals[0], out.shape).copy()
        except IndexError:
            log.debug("UV primvar of %s does not match its topology; using zeros", prim.GetPath())
        return out

    @staticmethod
    def _corner_normals(mesh, pts: np.ndarray, fvi: np.ndarray, corners: np.ndarray, face: np.ndarray,
                        mode: str = "smooth") -> np.ndarray:
        """Per-corner normals in the mesh frame.

        UsdGeom ignores authored normals on subdivision surfaces (subdivisionScheme other than "none") and so does
        RTX; most B1K meshes are "bilinear" with authored normals that are off by tens of degrees. Those get normals
        from the geometry: ``mode`` "smooth" (area-weighted per vertex) or "flat" (per face); "authored" keeps the
        authored ones regardless.
        """
        from pxr import UsdGeom

        vals = None
        if mode == "authored" or mesh.GetSubdivisionSchemeAttr().Get() == UsdGeom.Tokens.none:
            vals = mesh.GetNormalsAttr().Get()
        if vals is not None and len(vals):
            vals = np.asarray(vals, dtype=np.float64).reshape(-1, 3)
            interp = mesh.GetNormalsInterpolation()
            try:
                if interp == UsdGeom.Tokens.faceVarying:
                    return vals[corners].reshape(-1, 3)
                if interp in (UsdGeom.Tokens.vertex, UsdGeom.Tokens.varying):
                    return vals[fvi[corners]].reshape(-1, 3)
                if interp == UsdGeom.Tokens.uniform:
                    return np.repeat(vals[face], 3, axis=0)
            except IndexError:
                pass
        tri = pts[fvi[corners]]  # (T, 3, 3)
        fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])  # length = 2 x area
        if mode == "flat":
            n = np.repeat(fn, 3, axis=0)
        else:
            acc = np.zeros_like(pts)
            np.add.at(acc, fvi[corners].ravel(), np.repeat(fn, 3, axis=0))
            n = acc[fvi[corners]].reshape(-1, 3)
        return -n if mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded else n

    @staticmethod
    def _corner_tangents(p: np.ndarray, uv: np.ndarray) -> np.ndarray:
        """Per-corner dP/du and dP/dv of each triangle's UV parameterisation, (3T, 6); edges where UVs degenerate."""
        P = p.reshape(-1, 3, 3).astype(np.float64)
        U = uv.reshape(-1, 3, 2).astype(np.float64)
        e1, e2 = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
        d1, d2 = U[:, 1] - U[:, 0], U[:, 2] - U[:, 0]
        det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
        ok = np.abs(det) > 1e-12
        r = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)[:, None]
        t = np.where(ok[:, None], (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * r, e1)
        b = np.where(ok[:, None], (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) * r, e2)
        return np.repeat(np.concatenate([t, b], axis=1), 3, axis=0)

    def _build_lights(self, stage) -> None:
        """Sphere / disk / rect / distant lights as small area lights; dome lights only colour the sky.

        With ``normalize`` on, UsdLux divides radiance by the light's surface area (4 pi r^2 for spheres).
        """
        from pxr import Usd, UsdGeom

        from activemoma.envs.simulators.b1k_h100.shading import (
            LIGHT_DISK,
            LIGHT_DISTANT,
            LIGHT_RECT,
            LIGHT_SPHERE,
        )

        kinds = {"SphereLight": LIGHT_SPHERE, "DiskLight": LIGHT_DISK, "RectLight": LIGHT_RECT,
                 "DistantLight": LIGHT_DISTANT}
        xcache = UsdGeom.XformCache(Usd.TimeCode.Default())
        pos, axis, radiance, area, kind, paths, shapes = [], [], [], [], [], [], []
        dome = np.zeros(3)
        rng = Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate))
        for prim in rng:
            typ = prim.GetTypeName()
            if typ not in kinds and typ != "DomeLight":
                continue
            if UsdGeom.Imageable(prim).ComputeVisibility(Usd.TimeCode.Default()) == UsdGeom.Tokens.invisible:
                continue

            def get(name, default, prim=prim):
                attr = prim.GetAttribute(f"inputs:{name}")
                val = attr.Get() if attr else None
                return default if val is None else val

            rad = float(get("intensity", 1.0)) * 2.0 ** float(get("exposure", 0.0)) * np.asarray(
                get("color", (1.0, 1.0, 1.0)), dtype=np.float64)
            if typ == "DomeLight":
                dome += rad * self._mean_texture(get("texture:file", None))
                continue
            if not rad.any():  # switched off
                continue
            m = np.array(xcache.GetLocalToWorldTransform(prim))
            scale = float(np.linalg.norm(m[:3, :3], axis=1).mean())
            r = w = h = 0.0
            if typ in ("SphereLight", "DiskLight"):
                r = float(get("radius", 0.5)) * scale
                proj, surface = math.pi * r * r, (4 if typ == "SphereLight" else 1) * math.pi * r * r
            elif typ == "RectLight":
                w, h = float(get("width", 1.0)) * scale, float(get("height", 1.0)) * scale
                proj = surface = w * h
            else:
                proj = surface = 1.0
            if bool(get("normalize", False)) and typ != "DistantLight":
                rad = rad / max(surface, 1e-8)
            z = m[2, :3] / max(float(np.linalg.norm(m[2, :3])), 1e-12)
            pos.append(m[3, :3]), axis.append(-z), radiance.append(rad), area.append(proj), kind.append(kinds[typ])
            paths.append(prim.GetPath().pathString)
            unit = [m[j, :3] / max(float(np.linalg.norm(m[j, :3])), 1e-12) for j in (0, 1)]
            shapes.append({"kind": kinds[typ], "radius": r, "width": w, "height": h, "x": unit[0], "y": unit[1]})
        dev = self.device

        def t(x, shape):
            return torch.tensor(np.asarray(x, dtype=np.float32).reshape(shape), device=dev)

        self._lights = {"pos": t(pos, (-1, 3)), "axis": t(axis, (-1, 3)), "radiance": t(radiance, (-1, 3)),
                        "area": t(area, (-1,)), "kind": torch.tensor(kind, dtype=torch.long, device=dev)}
        self._light_paths = paths
        self._light_shapes = [{**sh_, "x": torch.tensor(sh_["x"], dtype=torch.float32, device=dev),
                               "y": torch.tensor(sh_["y"], dtype=torch.float32, device=dev)} for sh_ in shapes]
        self._sky_radiance = torch.tensor(dome, dtype=torch.float32, device=dev)
        log.info("nvdiffrast lights: %d (+ dome radiance %s)", len(pos), dome.round(1).tolist())

    @staticmethod
    def _mean_texture(asset) -> np.ndarray:
        """Mean linear colour of a dome texture (0.5 grey if it cannot be read)."""
        path = (getattr(asset, "resolvedPath", "") or getattr(asset, "path", "")) if asset is not None else ""
        try:
            a = _read_rgba(path)[..., :3]
            if not path.lower().endswith((".exr", ".hdr")):
                a = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
            return a.reshape(-1, 3).mean(0)
        except Exception:  # noqa: BLE001 - no texture: a neutral sky
            return np.full(3, 0.5)

    def _face_materials(self, prim, face: np.ndarray, materials: dict, mat_params: list) -> np.ndarray:
        """Material index of each triangle, honouring per-face GeomSubset bindings."""
        from pxr import UsdShade

        api = UsdShade.MaterialBindingAPI(prim)
        base = self._material_index(api.ComputeBoundMaterial()[0], prim, materials, mat_params)
        per_face = None
        for subset in api.GetMaterialBindSubsets():
            mat = UsdShade.MaterialBindingAPI(subset.GetPrim()).ComputeBoundMaterial()[0]
            idx = subset.GetIndicesAttr().Get()
            if not mat or not idx:
                continue
            if per_face is None:
                per_face = np.full(int(face.max()) + 1, base, dtype=np.int64)
            ids = np.asarray(idx, dtype=np.int64)
            per_face[ids[ids < len(per_face)]] = self._material_index(mat, prim, materials, mat_params)
        if per_face is None:
            return np.full(len(face), base, dtype=np.int64)
        return per_face[face]

    def _material_index(self, material, prim, materials: dict, mat_params: list) -> int:
        key = self._material_params(material, prim)
        if key not in materials:
            materials[key] = len(mat_params)
            mat_params.append(key)
        return materials[key]

    def _material_params(self, material, prim) -> Mat:
        from pxr import UsdShade

        texture, color, tint, add = None, DEFAULT_COLOR, (1.0, 1.0, 1.0), 0.0
        shader = None
        if material:
            src = material.ComputeSurfaceSource("mdl")
            shader = src[0] if src and src[0] else None
            if shader is None:
                for child in material.GetPrim().GetChildren():
                    if child.IsA(UsdShade.Shader):
                        shader = UsdShade.Shader(child)
                        break
        vals, spaces = {}, {}
        if shader is not None:
            for inp in shader.GetInputs():
                name, val = inp.GetBaseName(), inp.Get()
                if val is None:
                    continue
                vals[name] = val
                if self.pbr and inp.GetAttr().HasColorSpace():
                    spaces[name] = str(inp.GetAttr().GetColorSpace())
                if name == "diffuse_texture" or (texture is None and "diffuse" in name and "texture" in name):
                    texture = self._resolve_texture(val, prim) or texture
                elif name in COLOR_INPUTS:
                    color = tuple(float(c) for c in tuple(val)[:3])
                elif name == "diffuse_tint":
                    tint = tuple(float(c) for c in tuple(val)[:3])
                elif name == "albedo_add":
                    add = float(val)
        if not self.pbr:
            return Mat(texture, color, tint, add)

        asset = shader.GetSourceAsset("mdl") if shader is not None else None
        mdl = os.path.basename(asset.path).lower() if asset and asset.path else ""
        kind = (KIND_VRAY if "vray" in mdl else KIND_GLASS if "glass" in mdl else KIND_PBR if "omnipbr" in mdl
                else KIND_OTHER)

        def tex(name, raw=False):
            if not getattr(vals.get(name), "path", ""):
                return None
            found = self._resolve_texture(vals[name], prim)
            if not found:
                return None
            space = spaces.get(name, "auto")
            srgb = not raw and space != "raw" and (space == "sRGB" or found.lower().endswith(SRGB_EXTS))
            return found, srgb

        def num(name, default):
            try:
                return float(vals[name]) if name in vals else default
            except (TypeError, ValueError):
                return default

        def col(name, default):
            return tuple(float(c) for c in tuple(vals[name])[:3]) if name in vals else default

        if kind == KIND_VRAY:
            # OmniGibsonVRayMtl feeds every VRayMtl input from a texture; a missing one reads as zero.
            emission = tuple(c * num("emission_intensity", 0.0) / math.pi for c in col("emission_color", (1, 1, 1)))
            return Mat(texture, color, tint, add, kind, tex("glossiness_texture"), 0.0, tex("metalness_texture"), 0.0,
                       tex("normal_texture"), 10.0, tex("reflection_texture"), (0.0, 0.0, 0.0),
                       tex("reflection_ior_texture"), 1.6, emission)
        if kind == KIND_PBR and not any(n in vals for n in COLOR_INPUTS):
            color = (0.2, 0.2, 0.2)  # OmniPBR's diffuse_color_constant default
        emission = (0.0, 0.0, 0.0)
        if bool(vals.get("enable_emission", False)):
            emission = tuple(c * num("emissive_intensity", 40.0) / math.pi
                             for c in col("emissive_color", (1.0, 0.1, 0.1)))
        rough_tex = tex("reflectionroughness_texture") if num("reflection_roughness_texture_influence", 0) > 0 else None
        metal_tex = tex("metallic_texture") if num("metallic_texture_influence", 0) > 0 else None
        normal = tex("normalmap_texture", raw=True)
        return Mat(texture, color, tint, add, kind, rough_tex, num("reflection_roughness_constant", 0.5), metal_tex,
                   num("metallic_constant", 0.0), normal, num("bump_factor", 1.0) if normal else 0.0, None,
                   (0.0, 0.0, 0.0), None, num("glass_ior", 1.5), emission)

    @staticmethod
    def _resolve_texture(asset, prim) -> str | None:
        """Resolved texture path; B1K's decrypted layers may leave it unresolved, so fall back to the dataset."""
        from omnigibson.macros import gm

        path = getattr(asset, "resolvedPath", "") or ""
        if path and os.path.isfile(path):
            return path
        raw = getattr(asset, "path", "") or ""
        base = os.path.basename(raw)
        if not base:
            return None
        model = base.split("__")[0]
        hits = glob.glob(os.path.join(gm.DATA_PATH, "behavior-1k-assets", "objects", "*", model, "material", base))
        if not hits:
            hits = glob.glob(os.path.join(gm.DATA_PATH, "*", "objects", "*", model, "material", base))
        return hits[0] if hits else None

    def _load_texture(self, path: str, cap: int) -> np.ndarray | None:
        """RGB uint8 texture with its longer side at most ``cap`` pixels; None if unreadable."""
        key = f"{cap}:{path}"
        if key not in self._texture_cache:
            try:
                from PIL import Image

                with Image.open(path) as im:
                    im = im.convert("RGB")
                    scale = cap / max(im.size)
                    if scale < 1:
                        size = (max(1, round(im.width * scale)), max(1, round(im.height * scale)))
                        im = im.resize(size, getattr(Image, "Resampling", Image).BOX)
                    self._texture_cache[key] = np.asarray(im)
            except Exception as exc:  # noqa: BLE001 - a broken texture should not stop rendering
                log.debug("cannot load texture %s: %s", path, exc)
                self._texture_cache[key] = None
        return self._texture_cache[key]

    def _build_textures(self, mat_params: list, large_mats: set[int]) -> None:
        n = max(1, len(mat_params))
        color = np.tile(np.asarray(DEFAULT_COLOR, dtype=np.float32), (n, 1))
        tint = np.ones((n, 3), dtype=np.float32)
        add = np.zeros((n,), dtype=np.float32)
        caps = [TEX_CAP_LARGE if i in large_mats else TEX_CAP for i in range(len(mat_params))]
        # Decoding is the slow part (PIL releases the GIL); the results are cached by path.
        list(self._pool.map(lambda job: self._load_texture(*job),
                            [(m.texture, cap) for m, cap in zip(mat_params, caps, strict=True) if m.texture]))
        self._textures: list[torch.Tensor | None] = []
        for i, m in enumerate(mat_params):
            img = self._load_texture(m.texture, caps[i]) if m.texture else None
            self._textures.append(
                None if img is None else torch.from_numpy(img).to(self.device).permute(2, 0, 1)[None].half() / 255.0)
            color[i], tint[i], add[i] = m.color, m.tint, m.add
        dev = self.device
        self._mat_color = torch.from_numpy(color).to(dev)
        self._mat_tint = torch.from_numpy(tint).to(dev)
        self._mat_add = torch.from_numpy(add).to(dev)
        if self.pbr:
            self._build_aux(mat_params)

    def _build_aux(self, mat_params: list) -> None:
        """Per-material maps for pbr shading, packed as (1, 8, S, S): roughness (V-Ray: glossiness), metalness,
        bump gradient (V-Ray) or normal-map x / y (OmniPBR), IOR, reflection rgb. Missing maps hold constants."""
        t0 = time.time()
        n, S, dev = max(1, len(mat_params)), AUX_TEX_SIZE, self.device
        defaults = np.zeros((n, 8), np.float32)
        kind = np.zeros(n, np.int64)
        emission = np.zeros((n, 3), np.float32)
        glass = np.ones((n, 3), np.float32)
        bump = np.zeros(n, np.float32)

        def channels(m: Mat):
            vray = m.kind == KIND_VRAY
            return ((m.rough_tex, "mono", 0), (m.metal_tex, "mono", 1),
                    (m.bump_tex, "grad" if vray else "normal", 2), (m.ior_tex, "float", 4), (m.refl_tex, "color", 5))

        jobs = {}
        for m in mat_params:
            for tex, mode, _ in channels(m):
                if tex:
                    jobs[(tex[0], tex[1], mode, S, m.kind == KIND_VRAY)] = None
        for job, out in zip(list(jobs), self._pool.map(_cached_map, list(jobs)), strict=True):
            jobs[job] = out
        self._aux: list[torch.Tensor | None] = []
        for i, m in enumerate(mat_params):
            defaults[i] = (m.rough, m.metal, 0.0, 0.0, m.ior, *m.refl)
            kind[i], emission[i] = m.kind, m.emission
            if m.kind == KIND_GLASS:
                glass[i] = m.color
            maps = [(jobs.get((tex[0], tex[1], mode, S, m.kind == KIND_VRAY)), ch) for tex, mode, ch in channels(m)
                    if tex]
            maps = [(a, ch) for a, ch in maps if a is not None]
            if m.bump_tex and any(ch == 2 for _, ch in maps):
                bump[i] = m.bump
            if not maps:
                self._aux.append(None)
                continue
            aux = np.broadcast_to(defaults[i][:, None, None], (8, S, S)).astype(np.float16)
            for a, ch in maps:
                aux[ch:ch + a.shape[2]] = a.transpose(2, 0, 1)
            self._aux.append(torch.from_numpy(aux).to(dev)[None])
        self._aux_default = torch.from_numpy(defaults).to(dev)
        self._mat_kind = torch.from_numpy(kind).to(dev)
        self._mat_emission = torch.from_numpy(emission).to(dev)
        self._mat_glass = torch.from_numpy(glass).to(dev)
        self._mat_bump = torch.from_numpy(bump).to(dev)
        log.info("nvdiffrast pbr: %d material maps for %d materials (%.1f s)", len(jobs), len(mat_params),
                 time.time() - t0)

    # ------------------------------------------------------------------ per frame

    def _ensure_built(self) -> None:
        import omnigibson as og

        if self._sim is not og.sim:
            og.sim.add_callback_on_add_obj("nvdiffrast_stage", self.mark_dirty)
            og.sim.add_callback_on_remove_obj("nvdiffrast_stage", self.mark_dirty)
            self._sim = og.sim
            self._dirty = True
        if self._dirty or self._stage_id != id(og.sim.stage):
            self._build()

    def _without(self, hide: frozenset) -> dict:
        """Triangle subsets without the categories in ``hide`` (cached until the stage is rebuilt): all triangles,
        and in pbr mode the opaque and glass ones, each with their indices into self._tri."""
        if hide not in self._hidden:
            drop = [i for i, c in self._sem_to_class.items() if c in hide]
            keep = ~torch.isin(self._tri_sem, torch.tensor(drop, dtype=self._tri_sem.dtype, device=self.device))
            ids = keep.nonzero()[:, 0]
            sub = {"ids": ids, "tri": self._tri[ids].contiguous()}
            if self.pbr:
                for kind in ("opaque", "glass"):
                    all_ids = getattr(self, f"_{kind}_ids")
                    kept = all_ids[keep[all_ids]]
                    sub[f"{kind}_ids"], sub[f"tri_{kind}"] = kept, self._tri[kept].contiguous()
            self._hidden[hide] = sub
        return self._hidden[hide]

    def _sync_links(self) -> None:
        """Re-transform vertices of links whose world pose changed since the last frame.

        Poses come from USD, except for the links of movable objects other than robots, which come from PhysX:
        PhysX stops writing some bodies' poses back to USD (seen for cans of soda once an episode had moved them),
        and a new task instance placed in the same process then left them drawn where the previous instance had
        them, while physics, and every skill's check, had them elsewhere (ghost cans the robot tried to pick up).
        """
        from pxr import Usd, UsdGeom

        import omnigibson as og
        import omnigibson.utils.transform_utils as T

        stage = og.sim.stage
        xcache = UsdGeom.XformCache(Usd.TimeCode.Default())
        moved_dynamic = False
        for i, link in enumerate(self._links):
            if link is None:
                continue
            physics = self._physics_links.get(i)
            if physics is not None:
                rigid, scale = physics
                pos, quat = rigid.get_position_orientation()
                m = np.eye(4)
                m[:3, :3] = scale[:, None] * T.quat2mat(quat).cpu().numpy().T  # row-vector convention, as USD
                m[3, :3] = pos.cpu().numpy()
            else:
                prim = stage.GetPrimAtPath(link)
                if not prim:
                    continue
                m = np.array(xcache.GetLocalToWorldTransform(prim))
            prev = self._link_mats[i]
            if prev is not None and np.abs(m - prev).max() < 1e-7:
                continue
            self._link_mats[i] = m
            if self.pbr and self._dynamic_link[i]:
                # Links settle by sub-millimetre amounts every physics step even when holding still; only a
                # real move re-renders the robot's and small objects' shadow maps.
                ref = self._dyn_pose_at_version.get(i)
                moved_dynamic |= ref is None or np.abs(m - ref).max() > 1e-3
            s, e = self._link_ranges[i]
            if s == e:
                continue
            mt = torch.from_numpy(m.astype(np.float32)).to(self.device)
            self._world[s:e] = self._pos_local[s:e] @ mt[:3, :3] + mt[3, :3]
            if self.pbr:
                self._attr[s:e, 0:3] = self._world[s:e]
                self._attr[s:e, 3:6] = self._nrm_local[s:e] @ torch.linalg.inv(mt[:3, :3]).T
                self._attr[s:e, 6:9] = self._tan_local[s:e] @ mt[:3, :3]
                self._attr[s:e, 9:12] = self._bit_local[s:e] @ mt[:3, :3]
                if self._caster_link[i] and self._shadow_maps is not None:
                    built = self._caster_pose_at_shadows.get(i)
                    # Fixed-base links jitter slightly every physics step; only a real move (a door opening)
                    # re-renders the shadows.
                    if built is not None and (np.abs(m[3, :3] - built[3, :3]).max() > 1e-3
                                              or np.abs(m[:3, :3] - built[:3, :3]).max() > 1e-3):
                        self._shadow_maps = None
        if moved_dynamic:
            self._dyn_version += 1
            self._dyn_pose_at_version = {k: m for k, m in enumerate(self._link_mats)
                                         if m is not None and self._dynamic_link[k]}

    def render(self, sensor, modalities, shading: str | None = None, hide=None) -> dict:
        """Render ``modalities`` for an OmniGibson VisionSensor. Returns Replicator-style raw outputs.
        ``shading="basic"`` renders RGB with the cheap basic shading even in pbr mode (e.g. for video frames).
        ``hide``: object categories left out of the picture, e.g. {"ceilings"} for a camera looking into the house
        from above (lighting and shadows still include them)."""
        from pxr import Usd, UsdGeom

        import omnigibson as og

        unsupported = set(modalities) - SUPPORTED_MODALITIES - {"camera_params"}
        if unsupported:
            raise NotImplementedError(f"physics-only rendering does not provide {sorted(unsupported)}")
        self._ensure_built()
        if not self._hold_sync:
            self._sync_links()
        dr, dev = self._dr, self.device

        width, height = sensor.image_width, sensor.image_height
        fx = float(sensor.focal_length) / float(sensor.horizontal_aperture) * width
        fy = fx
        cam_world = np.array(UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(
            og.sim.stage.GetPrimAtPath(sensor.prim_path)))
        view = torch.from_numpy(np.linalg.inv(cam_world).astype(np.float32)).to(dev)

        p_cam = self._world @ view[:3, :3] + view[3, :3]
        a = (FAR + NEAR) / (NEAR - FAR)
        b = 2.0 * FAR * NEAR / (NEAR - FAR)
        z = p_cam[:, 2:3]
        clip = torch.cat([p_cam[:, 0:1] * (2 * fx / width), p_cam[:, 1:2] * (2 * fy / height), a * z + b, -z], dim=1)
        out = {}
        pbr = self.pbr and shading != "basic"
        sub = self._without(frozenset(hide)) if hide else None
        if not pbr or set(modalities) - {"rgb", "camera_params"}:
            tri = self._tri if sub is None else sub["tri"]
            rast, _ = dr.rasterize(self._glctx, clip[None].contiguous(), tri, resolution=[height, width])
            hit = rast[0, ..., 3] > 0
            tid = (rast[0, ..., 3].long() - 1).clamp(min=0)
            if sub is not None:
                tid = sub["ids"][tid]  # back to indices into self._tri
            pix_cam = dr.interpolate(p_cam[None].contiguous(), rast, tri)[0][0]

        if {"depth", "depth_linear"} & set(modalities):
            inf = torch.full_like(pix_cam[..., 0], float("inf"))
            if "depth_linear" in modalities:
                # Clamped at 0: a camera up against geometry (a wrist camera next to furniture where the last episode
                # left the robot) got a few cm below 0 from big triangles reaching behind it, and OmniGibson's reset
                # rejects the observation (Box(0, inf)): "Observation space does not match returned observations".
                out["depth_linear"] = torch.where(hit, (-pix_cam[..., 2]).clamp(min=0.0), inf)
            if "depth" in modalities:
                out["depth"] = torch.where(hit, pix_cam.norm(dim=-1), inf)
        if "rgb" in modalities:
            if pbr:
                out["rgb"] = self._render_rgb_pbr(sensor, clip, view, cam_world, fx, width, height, sub)
            else:
                out["rgb"] = self._shade(rast, hit, tid, pix_cam, view, tri)
        if "seg_instance" in modalities or "seg_instance_id" in modalities:
            inst = torch.where(hit, self._tri_inst[tid], torch.zeros_like(tid))
            labels = {str(i): label for i, label in self._inst_to_label.items()}
            if "seg_instance" in modalities:
                out["seg_instance"] = {"data": inst, "info": {"idToLabels": dict(labels)}}
            if "seg_instance_id" in modalities:
                out["seg_instance_id"] = {"data": inst, "info": {"idToLabels": dict(labels)}}
        if "seg_semantic" in modalities:
            sem = torch.where(hit, self._tri_sem[tid], torch.zeros_like(tid))
            labels = {str(i): {"class": c} for i, c in self._sem_to_class.items()}
            labels["0"] = {"class": "background"}
            out["seg_semantic"] = {"data": sem, "info": {"idToLabels": labels}}
        # nvdiffrast rows run bottom-up; Replicator images are top-down.
        for key, val in out.items():
            if isinstance(val, dict):
                val["data"] = torch.flip(val["data"], dims=[0])
            else:
                out[key] = torch.flip(val, dims=[0])
        return out

    def _shade(self, rast, hit, tid, pix_cam, view, tri) -> torch.Tensor:
        """Basic shading; ``tri`` are the triangles the view was rasterised with, ``tid`` indices into self._tri."""
        dr = self._dr
        uv = dr.interpolate(self._uv[None].contiguous(), rast, tri)[0][0]
        mat = self._tri_mat[tid]
        albedo = self._mat_color[mat].clone()
        frac = uv - torch.floor(uv)
        # grid_sample's y axis runs top-down; USD's v runs bottom-up.
        grid = torch.stack([frac[..., 0] * 2 - 1, (1 - frac[..., 1]) * 2 - 1], dim=-1)
        for m in torch.unique(mat[hit]).tolist():
            tex = self._textures[m]
            if tex is None:
                continue
            sel = hit & (mat == m)
            g = grid[sel].view(1, -1, 1, 2).to(tex.dtype)
            albedo[sel] = F.grid_sample(tex, g, mode="bilinear", align_corners=False)[0, :, :, 0].T.float()
        albedo = (albedo * self._mat_tint[mat] + self._mat_add[mat, None]).clamp(0, 1)

        # Flat normals of the visible triangles only.
        tv = self._world[self._tri[tid].long()]  # (H, W, 3 corners, 3)
        n_world = torch.linalg.cross(tv[..., 1, :] - tv[..., 0, :], tv[..., 2, :] - tv[..., 0, :])
        n_cam = torch.nn.functional.normalize(n_world @ view[:3, :3], dim=-1)
        v = torch.nn.functional.normalize(-pix_cam, dim=-1)
        shade = AMBIENT + (1 - AMBIENT) * (n_cam * v).sum(-1).abs()
        rgb = albedo * shade[..., None]
        bg = torch.tensor(BACKGROUND_RGB, device=self.device)
        rgb = torch.where(hit[..., None], rgb, bg)
        alpha = torch.full_like(rgb[..., :1], 1.0)
        return (torch.cat([rgb, alpha], dim=-1) * 255.0).round().to(torch.uint8)

    # ------------------------------------------------------------------ pbr

    def _sample_maps(self, mat: torch.Tensor, uv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-point linear diffuse colour ((texture or constant + albedo_add) * tint, as VRayMtl's Diffuse) and
        the 8 auxiliary channels. Points are sorted by material so each material samples one contiguous slice."""
        from activemoma.envs.simulators.b1k_h100.shading import srgb_to_linear

        order = torch.argsort(mat)
        mat_s = mat[order]
        frac = uv[order] - torch.floor(uv[order])
        grid = torch.stack([frac[:, 0] * 2 - 1, (1 - frac[:, 1]) * 2 - 1], dim=-1)
        base_s = self._mat_color[mat_s].clone()
        aux_s = self._aux_default[mat_s].clone()
        ids, counts = torch.unique_consecutive(mat_s, return_counts=True)
        start = 0
        for m, n in zip(ids.tolist(), counts.tolist(), strict=True):
            sl = slice(start, start + n)
            start += n
            tex, ax = self._textures[m], self._aux[m]
            if tex is None and ax is None:
                continue
            g = grid[sl].view(1, -1, 1, 2)
            if tex is not None:
                srgb = F.grid_sample(tex, g.to(tex.dtype), mode="bilinear", align_corners=False)[0, :, :, 0].T.float()
                base_s[sl] = srgb_to_linear(srgb)
            if ax is not None:
                aux_s[sl] = F.grid_sample(ax, g.to(ax.dtype), mode="bilinear", align_corners=False)[0, :, :, 0].T.float()
        base_s = ((base_s + self._mat_add[mat_s, None]) * self._mat_tint[mat_s]).clamp(0, 1)
        base, aux = torch.empty_like(base_s), torch.empty_like(aux_s)
        base[order], aux[order] = base_s, aux_s
        return base, aux

    def _ensure_shadows(self) -> None:
        """Shadow maps of geometry beyond ``shadow_near_m`` from each light, and soft profiles of what is nearer."""
        from activemoma.envs.simulators.b1k_h100.shading import (
            LIGHT_DISTANT,
            render_cube_shadow_maps,
            render_light_profiles,
        )

        if self._shadow_maps is not None:
            return
        t0 = time.time()
        p = self.params
        self._caster_pose_at_shadows = {i: m.copy() for i, m in enumerate(self._link_mats)
                                        if m is not None and self._caster_link[i]}
        self._dyn_maps = {}  # keyed by shadow-map slot, which may now belong to other lights
        self._shadow_light_idx = (self._lights["kind"] != LIGHT_DISTANT).nonzero()[:, 0]
        if len(self._shadow_light_idx) == 0 or len(self._tri_caster) == 0:
            self._shadow_maps = torch.zeros(0, 6, 1, 1, device=self.device)
            self._shadow_slot = torch.full((len(self._lights["pos"]),), -1, dtype=torch.long, device=self.device)
            return
        pos = self._lights["pos"][self._shadow_light_idx]
        shapes = [{**self._light_shapes[i], "pos": pos[k]} for k, i in enumerate(self._shadow_light_idx.tolist())]
        if p.shadow_cull_back:
            # Per light, only triangles whose (authored) normals face it: single-sided walls seen from behind let
            # its light through.
            corners = self._tri_caster.long()
            centre = self._world[corners].mean(1)
            normal = self._attr[corners, 3:6].mean(1)
            maps, profiles = [], []
            for k in range(len(pos)):
                tri = self._tri_caster[((pos[k] - centre) * normal).sum(-1) > 0].contiguous()
                maps.append(render_cube_shadow_maps(self._dr, self._glctx, self._world, tri, pos[k:k + 1],
                                                    SHADOW_MAP_SIZE, near=p.shadow_near_m))
                profiles.append(render_light_profiles(self._dr, self._glctx, self._world, tri, shapes[k:k + 1],
                                                      p.shadow_near_m, samples=p.profile_samples))
            self._shadow_maps, self._light_profiles = torch.cat(maps), torch.cat(profiles)
        else:
            self._shadow_maps = render_cube_shadow_maps(self._dr, self._glctx, self._world, self._tri_caster, pos,
                                                        SHADOW_MAP_SIZE, near=p.shadow_near_m)
            self._light_profiles = render_light_profiles(self._dr, self._glctx, self._world, self._tri_caster, shapes,
                                                         p.shadow_near_m, samples=p.profile_samples)
        if not p.fixture_shading:
            self._light_profiles = torch.ones_like(self._light_profiles)
        self._shadow_slot = torch.full((len(self._lights["pos"]),), -1, dtype=torch.long, device=self.device)
        self._shadow_slot[self._shadow_light_idx] = torch.arange(len(self._shadow_light_idx), device=self.device)
        open_frac = self._light_profiles.mean(dim=(1, 2, 3))
        log.info("nvdiffrast pbr: shadow maps and fixture profiles for %d lights (%.2f s); open fraction min %.2f "
                 "median %.2f", len(pos), time.time() - t0, float(open_frac.min()), float(open_frac.median()))

    def _shadow_maps_for(self, slots: torch.Tensor) -> torch.Tensor:
        """Shadow maps (len(slots), 6, R, R) for these slots: the baked ones, combined (nearest distance) with the
        robot's and small objects' (from their simplified proxy), which are rendered on demand and kept until those
        objects move."""
        from activemoma.envs.simulators.b1k_h100.shading import render_cube_shadow_maps_batched

        if self._proxy is None or not self.params.dynamic_shadows:
            return self._shadow_maps[slots]
        keys = slots.tolist()
        stale = sorted({k for k in keys if self._dyn_maps.get(k, (None,))[0] != self._dyn_version})
        if stale:
            self._tick("shadows")
            idx = torch.tensor(stale, device=self.device)
            lp = self._lights["pos"][self._shadow_light_idx[idx]]
            dyn = render_cube_shadow_maps_batched(self._dr, self._shadow_glctx, self._proxy_world().contiguous(),
                                                  self._proxy["tri"], lp, SHADOW_MAP_SIZE, near=0.05)
            combined = torch.minimum(self._shadow_maps[idx], dyn)
            for k, key in enumerate(stale):
                self._dyn_maps[key] = (self._dyn_version, combined[k])
            self._tick("dynamic_shadow_maps")
        return torch.stack([self._dyn_maps[k][1] for k in keys])

    def _light_visibility(self, points: torch.Tensor, normals: torch.Tensor, ids: torch.Tensor | None = None,
                          far: bool = True, dynamic: bool = True) -> torch.Tensor | None:
        """(L, P) visibility of lights ``ids`` (default all): fixture profile times the far shadow maps (baked ones
        and, with ``dynamic``, the robot's and small objects'), the latter weakened by shadow_strength (or left out
        with far=False)."""
        from activemoma.envs.simulators.b1k_h100 import shading as sh

        if not self._shadow_maps.numel():
            return None
        p, lights = self.params, self._lights
        ids = torch.arange(len(lights["pos"]), device=self.device) if ids is None else ids
        slot = self._shadow_slot[ids]  # -1 for lights without shadow maps (distant)
        vis = torch.ones(len(ids), len(points), device=self.device)
        has = (slot >= 0).nonzero()[:, 0]
        if len(has):
            s_ = slot[has]
            lp = lights["pos"][ids[has]]
            vis[has] = sh.cube_sample(self._light_profiles[s_], points[None] - lp[:, None])
            if far and p.shadow_strength > 0:
                maps = self._shadow_maps_for(s_) if dynamic else self._shadow_maps[s_]
                shadow = sh.shadow_visibility(maps, lp, points + normals * 0.02, p.shadow_bias_m, normals,
                                              p.shadow_slope)
                vis[has] = vis[has] * (1 - p.shadow_strength * (1 - shadow))
        return vis

    def _cull_lights(self, pos: torch.Tensor, nrm: torch.Tensor) -> torch.Tensor:
        """Indices of the lights that visibly light this frame, judged on a sparse subset of its points from their
        unshadowed, fixture-weighted irradiance relative to everything else reaching the point (ambient included)."""
        from activemoma.envs.simulators.b1k_h100 import shading as sh

        lights, p = self._lights, self.params
        n = len(lights["pos"])
        if n == 0 or not CULL_LIGHTS:
            return torch.arange(n, device=self.device)
        step = max(1, len(pos) // 4096)
        sp, sn = pos[::step], nrm[::step]
        wi, irr = sh._incident(sp, lights, p, None)
        c = (irr * (sn[None] * wi).sum(-1).clamp(min=0)[..., None]).mean(-1)  # (L, Ps)
        slot = self._shadow_slot
        has = (slot >= 0).nonzero()[:, 0]
        if self._shadow_maps.numel() and len(has):
            c[has] = c[has] * sh.cube_sample(self._light_profiles[slot[has]], sp[None] - lights["pos"][has][:, None])
        # The ambient term as an irradiance: ambient * albedo == exposure * albedo / pi * E.
        floor = math.pi * float(np.mean(p.ambient_sky)) * p.ambient / max(p.exposure, 1e-12)
        share = c / (c.sum(0, keepdim=True) + floor)
        return (share.amax(dim=1) > CULL_SHARE).nonzero()[:, 0]

    def _ensure_gi(self) -> None:
        """Bake (or load) the irradiance probes; static lighting, so once per stage."""
        if self._gi is not None:
            return
        self._gi = False
        if not self.params.gi_scale or len(self._tri_caster) == 0:
            return
        from activemoma.envs.simulators.b1k_h100 import gi
        from activemoma.envs.simulators.b1k_h100.shading import _face_views

        p, dev = self.params, self.device
        cverts = self._world[self._tri_caster.long().reshape(-1)]
        sample = cverts[:: max(1, len(cverts) // 2_000_000)]
        lo = torch.quantile(sample, 0.005, dim=0) - 0.1
        hi = torch.quantile(sample, 0.995, dim=0) + 0.1
        ext = (hi - lo).clamp(min=0.5)
        spacing = max(0.35, float((ext.prod() / p.gi_max_probes) ** (1 / 3)))
        dims = ((ext / spacing).floor().long() + 1).clamp(min=2)
        origin = lo + (ext - (dims - 1) * spacing) / 2
        key = hashlib.sha1(json.dumps({
            "v": 5, "tris": len(self._tri_caster), "lo": lo.tolist(), "hi": hi.tolist(),
            "normals": p.subdiv_normals,
            "verts": [round(float(x), 2) for x in cverts.double().sum(0)],
            "lights": [round(float(x), 2) for x in torch.cat([self._lights["pos"], self._lights["radiance"]], 1).sum(0)],
            "sky": self._sky_radiance.tolist(), "p": [p.shadow_bias_m, p.shadow_slope, p.shadow_near_m,
                                                       p.profile_samples, p.shadow_cull_back, p.fixture_shading,
                                                       p.shadow_strength,
                                                       p.gi_max_probes, p.gi_res,
                                                       p.light_scale]},
            sort_keys=True).encode()).hexdigest()
        cache = os.path.join(TEXCACHE, "gi", key + ".pt")
        views = _face_views(dev)
        if os.path.isfile(cache):
            try:
                self._gi = gi.ProbeGrid.from_state(torch.load(cache, map_location="cpu"), views)
                log.info("nvdiffrast pbr: GI probes %s loaded from %s", self._gi.dims, cache)
                return
            except Exception as exc:  # noqa: BLE001 - rebake
                log.warning("cannot load GI cache %s: %s", cache, exc)
        t0 = time.time()
        grid = self._bake_gi(origin, spacing, dims, views)
        self._gi = grid
        try:
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            tmp = f"{cache}.{os.getpid()}.tmp"
            torch.save(grid.state(), tmp)
            os.replace(tmp, cache)
        except OSError as exc:
            log.debug("cannot cache GI: %s", exc)
        log.info("nvdiffrast pbr: baked %d GI probes %s at %.2f m, %d valid (%.1f s) -> %s", len(grid.positions),
                 tuple(dims.tolist()), spacing, int(grid.valid.sum()), time.time() - t0, cache)

    @torch.no_grad()
    def _bake_gi(self, origin, spacing, dims, views):
        from activemoma.envs.simulators.b1k_h100 import gi
        from activemoma.envs.simulators.b1k_h100 import shading as sh

        dr, dev, p = self._dr, self.device, self.params
        R, near, far = p.gi_res, 0.05, 50.0
        nx, ny, nz = dims.tolist()
        ix, iy, iz = torch.meshgrid(*(torch.arange(n, device=dev) for n in (nx, ny, nz)), indexing="ij")
        probes = origin + spacing * torch.stack([ix, iy, iz], dim=-1).reshape(-1, 3).float()
        N = len(probes)
        flat = self._tri_caster.long().reshape(-1)
        cverts = self._world[flat].contiguous()
        cattr = torch.cat([self._attr[flat, 0:6], self._attr[flat, 12:14]], dim=1).contiguous()
        ctri = torch.arange(len(flat), dtype=torch.int32, device=dev).reshape(-1, 3)
        a, b = (far + near) / (near - far), 2.0 * far * near / (near - far)
        batch = max(1, int(3e8 // (24 * len(cverts))))
        texels = 6 * R * R
        hit = torch.zeros(N, texels, dtype=torch.bool, device=dev)
        dist = torch.full((N, texels), far, device=dev)
        gpos, gnrm, guv, gmat, gback = [], [], [], [], []
        for s in range(0, N, batch):
            pb = probes[s:s + batch]
            cam = torch.einsum("bvc,fkc->bfvk", cverts[None] - pb[:, None], views).reshape(-1, len(cverts), 3)
            z = cam[..., 2:3]
            clip = torch.cat([cam[..., 0:1], cam[..., 1:2], a * z + b, -z], dim=-1).contiguous()
            del cam, z
            rast, _ = dr.rasterize(self._glctx, clip, ctri, resolution=[R, R])
            del clip
            g = dr.interpolate(cattr[None], rast, ctri)[0].reshape(len(pb), texels, 8)
            h = (rast[..., 3] > 0).reshape(len(pb), texels)
            tid = (rast[..., 3].long() - 1).clamp(min=0).reshape(len(pb), texels)
            rel = g[..., 0:3] - pb[:, None]
            hit[s:s + len(pb)] = h
            dist[s:s + len(pb)] = torch.where(h, rel.norm(dim=-1), torch.full_like(h, far, dtype=torch.float32))
            n = F.normalize(g[..., 3:6], dim=-1)
            back = (n * rel).sum(-1) > 0  # the surface faces away from the probe
            n = torch.where(back[..., None], -n, n)
            gpos.append(g[..., 0:3][h]), gnrm.append(n[h]), guv.append(g[..., 6:8][h])
            gmat.append(self._tri_mat[self._caster_ids[tid[h]]]), gback.append(back[h])
        gpos, gnrm, guv, gmat, gback = (torch.cat(x) for x in (gpos, gnrm, guv, gmat, gback))

        # Direct light leaving each texel's surface towards the probe (diffuse), then the sky elsewhere.
        albedo = torch.empty_like(gpos)
        emitted = torch.empty_like(gpos)
        chunk = 1 << 18
        lights = self._lights
        for c in range(0, len(gpos), chunk):
            sl = slice(c, c + chunk)
            base, aux = self._sample_maps(gmat[sl], guv[sl])
            albedo[sl] = base * (1 - aux[:, 1:2].clamp(0, 1))
            vis = self._light_visibility(gpos[sl], gnrm[sl], dynamic=False)
            emitted[sl] = (albedo[sl] / math.pi * sh.light_irradiance(gpos[sl], gnrm[sl], lights, p, vis)
                           + self._mat_emission[gmat[sl]])
        dirs, solid = gi.cube_texels(views, R)
        proj = (gi.sh_basis(dirs) * solid[..., None]).reshape(texels, 9)
        # Channels 0-2 carry light from the stage's lights, 3-5 from the sky (dome), so the two can be weighed
        # separately afterwards (ShadingParams.gi_scale, sky_scale).
        sky = torch.cat([torch.zeros(3, device=dev), self._sky_radiance])
        back_frac = torch.zeros(N, device=dev)
        back_frac.index_put_((hit.nonzero()[:, 0],), gback.float(), accumulate=True)
        valid = back_frac / hit.sum(1).clamp(min=1) < 0.3

        def project(radiance):
            full = sky.expand(N, texels, 6).clone()
            full[hit] = radiance
            return torch.einsum("ntc,tk->nkc", full, proj)

        dist_maps = dist.reshape(N, 6, R, R)
        emitted = torch.cat([emitted, torch.zeros_like(emitted)], dim=1)
        albedo = albedo.repeat(1, 2)
        grid = gi.ProbeGrid(origin, spacing, dims.tolist(), project(emitted), dist_maps, valid, views)
        for _ in range(2):  # two more bounces
            bounce = albedo / math.pi * grid.irradiance(gpos, gnrm)
            grid = gi.ProbeGrid(origin, spacing, dims.tolist(), project(emitted + bounce), dist_maps, valid, views)
        return grid

    def _surface(self, g: torch.Tensor, tid: torch.Tensor, cam_pos: torch.Tensor) -> tuple[dict, torch.Tensor]:
        """Shading inputs of surface points from their interpolated vertex attributes (P, 14) and triangles, and the
        directions to the camera."""
        p, dev = self.params, self.device
        pos, nrm, tan, bit, uv = g[:, 0:3], g[:, 3:6], g[:, 6:9], g[:, 9:12], g[:, 12:14]
        mat = self._tri_mat[tid]
        vdir = F.normalize(cam_pos - pos, dim=-1)
        nrm = F.normalize(nrm, dim=-1)
        nrm = torch.where(((nrm * vdir).sum(-1) < 0)[:, None], -nrm, nrm)  # two-sided
        base, aux = self._sample_maps(mat, uv)
        vray = self._mat_kind[mat] == KIND_VRAY
        bump = self._mat_bump[mat] * p.bump_scale
        if bool((bump != 0).any()):
            tu = F.normalize(tan - nrm * (tan * nrm).sum(-1, keepdim=True), dim=-1)
            tv = F.normalize(bit - nrm * (bit * nrm).sum(-1, keepdim=True), dim=-1)
            gx, gy, b = aux[:, 2:3], aux[:, 3:4], bump[:, None]
            # V-Ray: base::file_bump_texture, n - factor * (dh/du t_u + dh/dv t_v); OmniPBR: tangent-space normal map
            # with flip_tangent_v (its default).
            n_vray = nrm - b * (gx * tu + gy * tv)
            n_pbr = b * gx * tu - b * gy * tv + (1 - gx * gx - gy * gy).clamp(min=0).sqrt() * nrm
            mapped = F.normalize(torch.where(vray[:, None], n_vray, n_pbr), dim=-1)
            nrm = torch.where((bump != 0)[:, None], mapped, nrm)
        rough = aux[:, 0].clamp(0, 1)
        refl = aux[:, 5:8].clamp(min=0)
        intensity = (refl * torch.tensor(LUMINANCE, device=dev)).sum(-1)
        ior = aux[:, 4]
        r0 = ((1 - ior) / (1 + ior)) ** 2
        surf = {"pos": pos, "normal": nrm, "base": base, "metal": aux[:, 1].clamp(0, 1),
                "alpha": torch.where(vray, (1 - rough) ** 2, rough ** 2),
                "w0": torch.where(vray, r0 * intensity, torch.full_like(r0, 0.04)),
                "w90": torch.where(vray, intensity, torch.ones_like(r0)),
                "tint": torch.where(vray[:, None], refl, torch.ones_like(refl)),
                "coat": vray.float(), "emission": self._mat_emission[mat]}
        return surf, vdir

    def _add_gi(self, surf: dict, vdir: torch.Tensor, spec_key: str | None = None) -> None:
        """Indirect light from the probes; with ``spec_key`` also their radiance in the mirror direction (blended
        towards the irradiance for rough surfaces), stored as surf[spec_key] and surf[spec_key + "_sky"]."""
        if not self._gi:
            return
        pos, nrm = surf["pos"], surf["normal"]
        irr = self._gi.irradiance(pos, nrm) / math.pi
        surf["gi"], surf["gi_sky"] = irr[:, :3], irr[:, 3:]
        if spec_key:
            mirror = F.normalize(2 * (nrm * vdir).sum(-1, keepdim=True) * nrm - vdir, dim=-1)
            rough = (surf["alpha"] / 0.5).clamp(0, 1)[:, None]
            spec = (1 - rough) * self._gi.radiance(pos, nrm, mirror) + rough * irr
            surf[spec_key], surf[spec_key + "_sky"] = spec[:, :3], spec[:, 3:]

    def _lights_for(self, surf: dict) -> tuple[dict, torch.Tensor | None, torch.Tensor]:
        """The lights that matter for these points, their visibility, and their indices."""
        ids = self._cull_lights(surf["pos"], surf["normal"])
        lights = {k: v[ids] for k, v in self._lights.items()}
        return lights, self._light_visibility(surf["pos"], surf["normal"], ids), ids

    def _render_rgb_pbr(self, sensor, clip, view, cam_world, fx, width, height, sub=None) -> torch.Tensor:
        from activemoma.envs.simulators.b1k_h100 import shading as sh

        dr, dev, p = self._dr, self.device, self.params
        tri_opaque, opaque_ids = (self._tri_opaque, self._opaque_ids) if sub is None else (
            sub["tri_opaque"], sub["opaque_ids"])
        tri_glass, glass_ids = (self._tri_glass, self._glass_ids) if sub is None else (sub["tri_glass"], sub["glass_ids"])
        S = SUPERSAMPLE
        H, W = height * S, width * S
        self._ensure_shadows()
        self._ensure_gi()
        self._tick()
        self.stage_ms["calls"] = self.stage_ms.get("calls", 0) + 1
        clip = clip[None].contiguous()
        rast, _ = dr.rasterize(self._glctx, clip, tri_opaque, resolution=[H, W])
        hit = rast[0, ..., 3] > 0
        tid = opaque_ids[(rast[0, ..., 3].long() - 1).clamp(min=0)]
        g = dr.interpolate(self._attr[None].contiguous(), rast, tri_opaque)[0][0]
        idx = hit.nonzero(as_tuple=True)
        cam_pos = torch.tensor(cam_world[3, :3], dtype=torch.float32, device=dev)
        self._tick("raster")
        surf, vdir = self._surface(g[idx], tid[idx], cam_pos)
        pos, nrm = surf["pos"], surf["normal"]
        self._tick("materials")
        dump_dir = os.environ.get("ACTIVEMOMA_NVD_DUMP_DIR")
        self._add_gi(surf, vdir, "gi_spec" if p.spec_env > 0 else ("gi_spec_dump" if dump_dir else None))
        self._tick("gi")
        lights, vis, ids = self._lights_for(surf)
        self.stage_ms["lights"] = self.stage_ms.get("lights", 0) + len(ids)
        self._tick("shadows")
        ao = None
        if p.ao_strength > 0:
            pc = torch.zeros(H, W, 3, device=dev)
            nc = torch.zeros(H, W, 3, device=dev)
            pc[idx] = pos @ view[:3, :3] + view[3, :3]
            nc[idx] = nrm @ view[:3, :3]
            ao = sh.ssao(pc, nc, hit, fx * S, p.ao_radius_m, p.ao_samples, max(64, W // 4))[idx]
        self._tick("ssao")
        if dump_dir:  # for fitting shadow_strength: the direct light without far shadows
            surf["direct_noshadow"] = sh.shade_components(
                surf, lights, p, vdir, self._light_visibility(pos, nrm, ids, far=False), None)["direct"]
        comp = sh.shade_components(surf, lights, p, vdir, vis, ao)
        img = torch.tensor(p.background, dtype=torch.float32, device=dev).expand(H, W, 3).clone()
        img[idx] = sh.compose(comp, p)
        self._tick("shade")

        glass_front = None
        if len(tri_glass):
            rg, _ = dr.rasterize(self._glctx, clip, tri_glass, resolution=[H, W])
            glass_front = (rg[0, ..., 3] > 0) & (~hit | (rg[0, ..., 2] < rast[0, ..., 2]))
            if glass_front.any():
                gid = glass_ids[(rg[0, ..., 3].long() - 1).clamp(min=0)[glass_front]]
                tint_g = self._mat_glass[self._tri_mat[gid]]
                # What RTX shows through OmniGlass: dimmed geometry, but the sky bright through windows. (Modelling
                # its refraction more closely -- glass layers, translucency/worldEps, Fresnel -- did not fit better.)
                trans = torch.where(hit[glass_front][:, None],
                                    torch.tensor(p.glass_transmission, dtype=torch.float32, device=dev),
                                    torch.tensor(p.glass_sky_transmission, dtype=torch.float32, device=dev))
                refl_g = torch.tensor(p.glass_reflect, dtype=torch.float32, device=dev)
                img[glass_front] = img[glass_front] * trans * tint_g + refl_g

        if dump_dir:
            extra = {"pos": pos, "nrm": nrm}
            for k in ("gi_spec_dump", "gi_spec_dump_sky"):
                if k in surf:
                    extra[k] = surf[k]
            pc = torch.zeros(H, W, 3, device=dev)
            nc = torch.zeros(H, W, 3, device=dev)
            pc[idx] = pos @ view[:3, :3] + view[3, :3]
            nc[idx] = nrm @ view[:3, :3]
            for r in (0.5, 1.0, 2.0):  # ambient occlusion at several radii, for fitting
                extra[f"ao_r{r}"] = sh.ssao(pc, nc, hit, fx * S, r, p.ao_samples, max(64, W // 4))[idx]
            self._dump(dump_dir, sensor, {**comp, **extra}, idx, hit, glass_front, H, W, S)
        self._tick("glass")
        srgb = sh.tone_map(img, p)
        if S > 1:
            srgb = F.avg_pool2d(srgb.permute(2, 0, 1)[None], S)[0].permute(1, 2, 0)
        srgb = sh.gaussian_blur(srgb, p.post_blur_px)
        out = (torch.cat([srgb, torch.ones_like(srgb[..., :1])], dim=-1) * 255.0).round().to(torch.uint8)
        self._tick("tonemap")
        return out

    @staticmethod
    def _dump(dump_dir, sensor, comp, idx, hit, glass_front, H, W, S) -> None:
        """Shading components pooled to the output resolution (rows top-down), for fitting ShadingParams."""

        def pool(x, dtype=torch.bfloat16):  # (H, W, C) -> (h, w, C), image rows; bf16: radiance exceeds fp16's range
            x = F.avg_pool2d(x.permute(2, 0, 1)[None], S)[0].permute(1, 2, 0) if S > 1 else x
            return torch.flip(x, dims=[0]).to(dtype).cpu()

        glass = glass_front if glass_front is not None else torch.zeros_like(hit)
        out = {"hit": pool(hit[..., None].float())[..., 0], "glass": pool(glass[..., None].float())[..., 0]}
        for key, val in comp.items():
            full = torch.zeros(H, W, val.shape[1] if val.dim() == 2 else 1, device=val.device)
            full[idx] = val if val.dim() == 2 else val[:, None]
            out[key] = pool(full, torch.float32 if key == "pos" else torch.bfloat16)
        name = sensor.name.split(":")[1] if ":" in sensor.name else sensor.name
        os.makedirs(dump_dir, exist_ok=True)
        torch.save(out, os.path.join(dump_dir, f"{name}_pbr.pt"))
