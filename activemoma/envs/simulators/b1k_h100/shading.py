"""Physically based shading for the physics-only renderer, approximating Isaac's RTX look on B1K stages.

Pure torch on G-buffers, so it can be tuned without Isaac. Per pixel:

* direct light from the stage's UsdLux lights (sphere, disk and rect lights as small area lights with
  inverse-square falloff, ``normalize`` honoured; distant lights), with cube shadow maps of static geometry;
* the BRDFs of B1K's two material families, following their MDL:
  - OmniGibsonVRayMtl -> vray_materials::VRayMtl: a Lambert base, blended by metalness into a glossy lobe
    tinted by the diffuse colour; over it a glossy layer tinted by the Reflection colour whose weight runs
    from R0 * I (facing) to I (grazing), I = luminance(Reflection), R0 from the IOR map,
    roughness = (1 - glossiness)^2; on top a rough (roughness 1) coat with IOR 1.6;
  - OmniPBR: metallic / roughness with a 0.04 dielectric F0;
* a hemisphere ambient term standing in for RTX's indirect lighting, attenuated by screen-space ambient
  occlusion, plus emission;
* exposure, white balance and the ACES filmic curve, then sRGB.

Shading is split into ``shade_components`` (what depends on geometry, materials and lights) and ``compose``
(cheap, depends only on the free constants), so the constants in ``ShadingParams`` can be fitted to RTX frames
of the same views by gradient descent (scripts/b1k_render_fit.py).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

LIGHT_SPHERE, LIGHT_DISK, LIGHT_RECT, LIGHT_DISTANT = 0, 1, 2, 3
COAT_F0 = ((1 - 1.6) / (1 + 1.6)) ** 2  # VRayMtl's coat: fresnel_layer(ior 1.6), roughness 1


@dataclass
class ShadingParams:
    """Defaults are fitted to OmniGibson's RTX frames (scripts/b1k_render_fit.py --uniform-ambient --no-spec-env
    on picking_up_trash and turning_on_radio instance 1, 48 frames, with the robot's and furniture's shadows;
    PSNR 27.8 dB on the fitted pixels, before the post blur).
    OmniGibson's RTX setup: fixed camera exposure (ISO 100, 1/50 s, f/5), ACES, GI and AO on, and a uniform
    ambient light (sceneDb ambientLightIntensity 1) that dominates the look."""

    exposure: float = 8.83e-4           # scene radiance (USD light units) -> display linear
    light_scale: float = 1.0
    gi_scale: float = 0.70              # baked indirect light (gi.py), in the same units as direct light
    ambient: float = 1.0                # uniform ambient (RTX's ambient light), display linear, times albedo
    ambient_sky: tuple = (0.182, 0.198, 0.195)  # ... for upward normals
    ambient_ground: tuple = (0.182, 0.198, 0.195)  # ... and downward ones
    ao_strength: float = 0.47           # screen-space AO on the ambient and indirect light (RTX has AO on)
    ao_radius_m: float = 0.5
    ao_samples: int = 12
    spec_ambient: float = 0.075
    spec_env: float = 0.0               # reflections of the GI probes' (blurry) radiance on glossy surfaces
    white_balance: tuple = (1.003, 0.998, 0.999)
    tone_gamma: float = 0.991           # applied to the tone-mapped value before sRGB encoding
    post_blur_px: float = 0.75          # Gaussian sigma on the final image: RTX's DLSS upscaling looks this soft
    background: tuple = (0.630, 0.881, 1.153)  # display linear, where no geometry is hit (windows)
    sky_scale: float = 0.53             # indirect light from the dome (sky), relative to its USD radiance
    shadow_bias_m: float = 0.03
    shadow_slope: float = 1.5           # slope-scaled bias, in shadow-map texels
    shadow_near_m: float = 0.3          # geometry this near a light (a fixture) shapes it softly, see profiles
    profile_samples: int = 16           # points on a light's surface used for its fixture profile
    fixture_shading: bool = True        # False: geometry within shadow_near_m of a light does not occlude it at all
    shadow_strength: float = 1.0        # how much far occluders (walls, furniture) darken a light
    dynamic_shadows: bool = True        # the robot and small movable objects cast shadows too
    shadow_cull_back: bool = False      # only faces turned towards a light (by their normals) cast its shadows
    bump_scale: float = 1.0             # multiplies each material's bump / normal-map strength
    subdiv_normals: str = "flat"        # normals of subdivision meshes, whose authored ones RTX ignores: flat/smooth
    min_alpha: float = 0.02
    glass_transmission: tuple = (0.301, 0.317, 0.0003)  # OmniGlass in front of geometry: behind * this + reflect
    glass_sky_transmission: tuple = (0.882, 0.896, 0.889)  # ... in front of the sky (windows); RTX shows it bright
    glass_reflect: tuple = (0.007, 0.003, 0.032)  # display linear
    emission_scale: float = 1.0
    gi_max_probes: int = 6000
    gi_res: int = 12                    # probe cube-map faces are gi_res x gi_res
    extra: dict = field(default_factory=dict)


def srgb_to_linear(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055).clamp(min=0) ** 2.4)


def linear_to_srgb(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0, 1)
    return torch.where(x <= 0.0031308, x * 12.92, 1.055 * x.clamp(min=0.0031308) ** (1 / 2.4) - 0.055)


def aces(x: torch.Tensor) -> torch.Tensor:
    """Narkowicz's fit of the ACES filmic curve."""
    return ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0, 1)


def _vec(v, ref: torch.Tensor) -> torch.Tensor:
    return v if isinstance(v, torch.Tensor) else torch.tensor(v, dtype=ref.dtype, device=ref.device)


# ---------------------------------------------------------------------------------------------- shadows

# Cube faces as (forward, up) in world coordinates, OpenGL cube-map convention.
_FACES = (
    ((1, 0, 0), (0, -1, 0)), ((-1, 0, 0), (0, -1, 0)),
    ((0, 1, 0), (0, 0, 1)), ((0, -1, 0), (0, 0, -1)),
    ((0, 0, 1), (0, -1, 0)), ((0, 0, -1), (0, -1, 0)),
)


def _face_views(device) -> torch.Tensor:
    """(6, 3, 3) rotations taking world directions into each face's camera frame (x right, y up, -z fwd)."""
    views = []
    for fwd, up in _FACES:
        f = torch.tensor(fwd, dtype=torch.float32)
        u = torch.tensor(up, dtype=torch.float32)
        r = torch.linalg.cross(f, u)
        views.append(torch.stack([r, u, -f]))  # rows: camera axes in world coordinates
    return torch.stack(views).to(device)


_FACE_TABLES: dict = {}


def face_coords(d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cube face of directions d (..., 3) and their face coordinates in [-1, 1] (x right, y up), matching the
    cube maps rendered with _face_views. A face's axes are signed coordinate axes, so no rotation is gathered."""
    key = str(d.device)
    if key not in _FACE_TABLES:
        v = _face_views(d.device)
        tables = []
        for row in (0, 1):
            idx = v[:, row].abs().argmax(-1)
            tables += [idx, v[:, row].gather(1, idx[:, None])[:, 0]]
        _FACE_TABLES[key] = tables
    ridx, rsign, uidx, usign = _FACE_TABLES[key]
    axis = d.abs().argmax(dim=-1)
    a = torch.gather(d, -1, axis[..., None])[..., 0]
    face = axis * 2 + (a < 0).long()
    z = a.abs().clamp(min=1e-9)
    x = rsign[face] * torch.gather(d, -1, ridx[face][..., None])[..., 0] / z
    y = usign[face] * torch.gather(d, -1, uidx[face][..., None])[..., 0] / z
    return face, x, y


def render_cube_shadow_maps(dr, glctx, verts: torch.Tensor, tri: torch.Tensor, light_pos: torch.Tensor,
                            size: int = 512, near=0.01, far: float = 30.0) -> torch.Tensor:
    """Distance from each light to the nearest static surface, (L, 6, size, size); far where nothing is hit.

    Geometry closer than ``near`` (per light, or one value) along a cube face's axis is clipped away.
    """
    views = _face_views(verts.device)
    nears = [float(x) for x in near] if hasattr(near, "__len__") else [float(near)] * len(light_pos)
    out = torch.full((len(light_pos), 6, size, size), far, device=verts.device)
    for i, lp in enumerate(light_pos):
        a = (far + nears[i]) / (nears[i] - far)
        b = 2.0 * far * nears[i] / (nears[i] - far)
        rel = verts - lp  # (V, 3)
        cam = torch.einsum("vc,fkc->fvk", rel, views)  # (6, V, 3) camera-frame coordinates
        z = cam[..., 2:3]
        clip = torch.cat([cam[..., 0:1], cam[..., 1:2], a * z + b, -z], dim=-1).contiguous()
        rast, _ = dr.rasterize(glctx, clip, tri, resolution=[size, size])
        dist = dr.interpolate(rel.norm(dim=-1, keepdim=True)[None].expand(6, -1, -1).contiguous(), rast, tri)[0]
        out[i] = torch.where(rast[..., 3] > 0, dist[..., 0], torch.full_like(dist[..., 0], far))
    return out


def cube_sample(maps: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """Bilinear lookup of cube maps (L, 6, R, R) along directions d (L, P, 3) -> (L, P); faces do not blend."""
    L, _, R, _ = maps.shape
    face, x, y = face_coords(d)
    u = ((x * 0.5 + 0.5) * R - 0.5).clamp(0, R - 1)
    v = ((y * 0.5 + 0.5) * R - 0.5).clamp(0, R - 1)
    u0, v0 = u.floor().long().clamp(max=R - 2), v.floor().long().clamp(max=R - 2)
    fu, fv = u - u0, v - v0
    flat = maps.reshape(L, 6 * R * R)

    def tap(du, dv):
        return torch.gather(flat, 1, face * R * R + (v0 + dv) * R + (u0 + du))

    return ((tap(0, 0) * (1 - fu) + tap(1, 0) * fu) * (1 - fv) + (tap(0, 1) * (1 - fu) + tap(1, 1) * fu) * fv)


def light_samples(kind: int, radius: float, width: float, height: float, x: torch.Tensor, y: torch.Tensor,
                  n: int) -> torch.Tensor:
    """(n, 3) offsets spread over a light's emitting shape: a sphere's surface, a disk or a rectangle in its
    local x-y plane."""
    k = torch.arange(n, dtype=torch.float32, device=x.device) + 0.5
    golden = math.pi * (3 - math.sqrt(5))
    if kind == LIGHT_SPHERE:
        zc = 1 - 2 * k / n
        r = (1 - zc * zc).clamp(min=0).sqrt()
        z_axis = torch.linalg.cross(x, y)
        return radius * (r[:, None] * (torch.cos(k * golden)[:, None] * x + torch.sin(k * golden)[:, None] * y)
                         + zc[:, None] * z_axis)
    if kind == LIGHT_DISK:
        r = radius * (k / n).sqrt()
        return r[:, None] * (torch.cos(k * golden)[:, None] * x + torch.sin(k * golden)[:, None] * y)
    if kind == LIGHT_RECT:
        side = max(1, round(math.sqrt(n)))
        g = (torch.arange(side, dtype=torch.float32, device=x.device) + 0.5) / side - 0.5
        gu, gv = torch.meshgrid(g * width, g * height, indexing="ij")
        return gu.reshape(-1, 1) * x + gv.reshape(-1, 1) * y
    return torch.zeros(1, 3, device=x.device)


def render_light_profiles(dr, glctx, verts: torch.Tensor, tri: torch.Tensor, lights: list[dict], reach: float,
                          res: int = 32, samples: int = 16) -> torch.Tensor:
    """(L, 6, res, res) fraction of each light's emitting area that geometry within ``reach`` (a fixture: can,
    shade, track head, the ceiling right above) leaves visible in each direction: a soft, IES-like profile.

    lights: dicts with ``pos`` (3,), ``kind``, ``radius``, ``width``, ``height``, local axes ``x`` and ``y``.
    """
    views = _face_views(verts.device)
    near, far = 0.002, reach
    a, b = (far + near) / (near - far), 2.0 * far * near / (near - far)
    corners = verts[tri.long()]  # (T, 3, 3)
    centre = corners.mean(1)
    extent = (corners - centre[:, None]).norm(dim=-1).max(1).values
    out = torch.ones(len(lights), 6, res, res, device=verts.device)
    for i, light in enumerate(lights):
        size = max(light["radius"], 0.5 * math.hypot(light["width"], light["height"]))
        near_tris = ((centre - light["pos"]).norm(dim=-1) - extent < reach + size).nonzero()[:, 0]
        if len(near_tris) == 0:
            continue
        sub = corners[near_tris].reshape(-1, 3)
        sub_tri = torch.arange(len(sub), dtype=torch.int32, device=verts.device).reshape(-1, 3)
        pts = light["pos"] + light_samples(light["kind"], light["radius"], light["width"], light["height"],
                                           light["x"], light["y"], samples)
        covered = torch.zeros(6, res, res, device=verts.device)
        for s in range(0, len(pts), 4):  # four samples (24 views) per rasterisation: lights next to a large mesh
            chunk = pts[s:s + 4]           # (ceiling, walls) otherwise need several GB at once
            cam = torch.einsum("svc,fkc->sfvk", sub[None] - chunk[:, None], views).reshape(-1, len(sub), 3)
            z = cam[..., 2:3]
            clip = torch.cat([cam[..., 0:1], cam[..., 1:2], a * z + b, -z], dim=-1).contiguous()
            rast, _ = dr.rasterize(glctx, clip, sub_tri, resolution=[res, res])
            covered += (rast[..., 3] > 0).float().reshape(len(chunk), 6, res, res).sum(0)
        out[i] = 1 - covered / len(pts)
    return out


def render_cube_shadow_maps_batched(dr, glctx, verts: torch.Tensor, tri: torch.Tensor, light_pos: torch.Tensor,
                                    size: int, near: float = 0.01, far: float = 30.0,
                                    chunk: int = 8) -> torch.Tensor:
    """render_cube_shadow_maps for small meshes: all faces of ``chunk`` lights in one rasterisation."""
    views = _face_views(verts.device)
    a = (far + near) / (near - far)
    b = 2.0 * far * near / (near - far)
    out = []
    for s in range(0, len(light_pos), chunk):
        lp = light_pos[s:s + chunk]
        rel = verts[None] - lp[:, None]  # (C, V, 3)
        cam = torch.einsum("lvc,fkc->lfvk", rel, views).reshape(-1, len(verts), 3)
        z = cam[..., 2:3]
        clip = torch.cat([cam[..., 0:1], cam[..., 1:2], a * z + b, -z], dim=-1).contiguous()
        rast, _ = dr.rasterize(glctx, clip, tri, resolution=[size, size])
        dist = rel.norm(dim=-1, keepdim=True).repeat_interleave(6, dim=0).contiguous()  # (C * 6, V, 1)
        d = dr.interpolate(dist, rast, tri)[0][..., 0]
        out.append(torch.where(rast[..., 3] > 0, d, torch.full_like(d, far)).reshape(len(lp), 6, size, size))
    return torch.cat(out)


def shadow_visibility(maps: torch.Tensor, light_pos: torch.Tensor, points: torch.Tensor, bias: float,
                      normals: torch.Tensor | None = None, slope: float = 0.0) -> torch.Tensor:
    """(L, P) visibility in [0, 1] of points (P, 3) from each light, 2x2 percentage-closer filtered.

    With normals, the bias grows with the depth a texel spans on a surface seen at a grazing angle.
    """
    L, _, S, _ = maps.shape
    d = points[None] - light_pos[:, None]  # (L, P, 3), light -> point
    dist = d.norm(dim=-1)
    if normals is not None and slope > 0:
        cos = (-(d / dist.clamp(min=1e-6)[..., None]) * normals[None]).sum(-1).clamp(0.05, 1)
        bias = bias + (slope * 2.0 / S * dist * (1 - cos * cos).sqrt() / cos).clamp(max=0.5)
    face, x, y = face_coords(d)  # (L, P)
    u = (x * 0.5 + 0.5) * S - 0.5
    v = (y * 0.5 + 0.5) * S - 0.5
    # nvdiffrast rows run bottom-up, matching v.
    u0, v0 = u.floor().long(), v.floor().long()
    flat = maps.reshape(L, 6 * S * S)
    vis = torch.zeros_like(dist)
    for du in (0, 1):
        for dv in (0, 1):
            uu = (u0 + du).clamp(0, S - 1)
            vv = (v0 + dv).clamp(0, S - 1)
            stored = torch.gather(flat, 1, face * S * S + vv * S + uu)
            vis += (dist <= stored + bias).float()
    return vis * 0.25


# ------------------------------------------------------------------------------------------- AO

def ssao(pos_cam: torch.Tensor, nrm_cam: torch.Tensor, hit: torch.Tensor, focal_px: float,
         radius_m: float, samples: int, max_px: int = 64) -> torch.Tensor:
    """Alchemy-style ambient obscurance from the view-space position and normal buffers. (H, W) in [0, 1]."""
    H, W, _ = pos_cam.shape
    depth = (-pos_cam[..., 2]).clamp(min=1e-3)
    r_px = (radius_m * focal_px / depth).clamp(2, max_px)
    ys, xs = torch.meshgrid(torch.arange(H, device=pos_cam.device), torch.arange(W, device=pos_cam.device),
                            indexing="ij")
    occl = torch.zeros_like(depth)
    golden = math.pi * (3 - math.sqrt(5))
    jitter = (((xs * 7 + ys * 13) % 16).float() / 16.0) * 2 * math.pi
    for k in range(samples):
        t = (k + 0.5) / samples
        ang = k * golden + jitter
        sx = (xs + torch.cos(ang) * r_px * t).round().long().clamp(0, W - 1)
        sy = (ys + torch.sin(ang) * r_px * t).round().long().clamp(0, H - 1)
        v = pos_cam[sy, sx] - pos_cam
        vv = (v * v).sum(-1)
        occl += ((v * nrm_cam).sum(-1) - 0.02 * depth).clamp(min=0) / (vv + 1e-2) * hit[sy, sx].float()
    ao = (1 - 2.0 * radius_m * occl / samples).clamp(0, 1)
    return torch.where(hit, ao, torch.ones_like(ao))


# --------------------------------------------------------------------------------------- shading

def _schlick(w0: torch.Tensor, w90: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
    return w0 + (w90 - w0) * (1 - cos).clamp(0, 1) ** 5


def _incident(pos: torch.Tensor, lights: dict, params: ShadingParams,
              visibility: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
    """Unit directions to the lights (L, P, 3) and the irradiance they deliver normal to them (L, P, 3)."""
    kind = lights["kind"][:, None]
    distant = kind == LIGHT_DISTANT
    d = lights["pos"][:, None] - pos[None]  # (L, P, 3)
    dist2 = (d * d).sum(-1).clamp(min=0.01)
    wi = torch.where(distant[..., None], -lights["axis"][:, None].expand_as(d), d / dist2.sqrt()[..., None])
    emit_cos = torch.where((kind == LIGHT_DISK) | (kind == LIGHT_RECT),
                           (-(wi * lights["axis"][:, None]).sum(-1)).clamp(min=0), torch.ones_like(dist2))
    falloff = torch.where(distant, torch.ones_like(dist2), lights["area"][:, None] * emit_cos / dist2)
    irr = lights["radiance"][:, None] * params.light_scale * falloff[..., None]
    if visibility is not None:
        irr = irr * visibility[..., None]
    return wi, irr


def light_irradiance(pos: torch.Tensor, nrm: torch.Tensor, lights: dict, params: ShadingParams,
                     visibility: torch.Tensor | None) -> torch.Tensor:
    """Direct irradiance (P, 3) on surfaces with unit normals (P, 3)."""
    if not lights["pos"].numel():
        return torch.zeros_like(pos)
    wi, irr = _incident(pos, lights, params, visibility)
    return (irr * (nrm[None] * wi).sum(-1).clamp(min=0)[..., None]).sum(0)


def direct_light(surf: dict, lights: dict, params: ShadingParams, view_dir: torch.Tensor,
                 visibility: torch.Tensor | None) -> torch.Tensor:
    """Direct radiance (P, 3) from all lights at once; tensors are (L, P, ...).

    BRDF = coat * Fc * glossy(1) + (1 - coat * Fc) * [F * tint * glossy(a) + (1 - F) * ((1 - m) * base / pi
    + m * base * glossy(a))], with F running from w0 to w90 and Fc the coat's Fresnel term.
    """
    n, v = surf["normal"][None], view_dir[None]
    base, metal = surf["base"][None], surf["metal"][None, :, None]
    alpha = surf["alpha"].clamp(min=params.min_alpha)[None]
    w0, w90 = surf["w0"][None], surf["w90"][None]
    tint, coat = surf["tint"][None], surf["coat"][None]
    wi, irr = _incident(surf["pos"], lights, params, visibility)
    h = F.normalize(wi + v, dim=-1)
    n_l = (n * wi).sum(-1).clamp(0, 1)
    n_v = (n * v).sum(-1).clamp(1e-4, 1)
    n_h = (n * h).sum(-1).clamp(0, 1)
    v_h = (v * h).sum(-1).clamp(0, 1)
    a2 = alpha * alpha
    dnm = n_h * n_h * (a2 - 1) + 1
    ndf = a2 / (math.pi * dnm * dnm).clamp(min=1e-7)
    gv = n_l * torch.sqrt(a2 + (1 - a2) * n_v * n_v)
    gl = n_v * torch.sqrt(a2 + (1 - a2) * n_l * n_l)
    glossy = (ndf * 0.5 / (gv + gl).clamp(min=1e-6))[..., None]  # GGX with height-correlated Smith
    glossy_coat = (0.5 / (math.pi * (n_l + n_v).clamp(min=1e-4)))[..., None]  # the same at roughness 1
    fr = _schlick(w0, w90, v_h)[..., None]
    fc = (coat * _schlick(torch.full_like(v_h, COAT_F0), torch.ones_like(v_h), v_h))[..., None]
    surface = fr * tint * glossy + (1 - fr) * ((1 - metal) * base / math.pi + metal * base * glossy)
    brdf = fc * glossy_coat + (1 - fc) * surface
    return (irr * n_l[..., None] * brdf).sum(0)


def shade_components(surf: dict, lights: dict, params: ShadingParams, view_dir: torch.Tensor,
                     visibility: torch.Tensor | None, ao: torch.Tensor | None, chunk: int = 262144) -> dict:
    """Per-point terms that ``compose`` combines with the free constants. All (P, 3) unless noted.

    surf: per point ``pos`` (world), ``normal`` (world, unit), ``base`` (linear albedo), ``metal``, ``alpha``
          (GGX width), ``w0`` / ``w90`` (weight of the glossy layer facing / grazing), ``tint`` (its colour),
          ``coat`` (0 or 1), ``emission`` (linear radiance); view_dir points from the surface to the camera.
    lights: ``pos`` (L, 3), ``axis`` (L, 3) emission direction, ``radiance`` (L, 3), ``area`` (L,),
            ``kind`` (L,). visibility: (L, P) or None. Points are processed in chunks to bound memory.
    """
    P = surf["pos"].shape[0]
    direct = torch.zeros_like(surf["base"])
    if lights["pos"].numel():
        for s in range(0, P, chunk):
            part = {k: val[s:s + chunk] for k, val in surf.items()}
            vis = None if visibility is None else visibility[:, s:s + chunk]
            direct[s:s + chunk] = direct_light(part, lights, params, view_dir[s:s + chunk], vis)
    n_v = (surf["normal"] * view_dir).sum(-1).clamp(0, 1)
    fr = _schlick(surf["w0"], surf["w90"], n_v)[:, None]
    fc = (surf["coat"] * _schlick(torch.full_like(n_v, COAT_F0), torch.ones_like(n_v), n_v))[:, None]
    base, metal = surf["base"], surf["metal"][:, None]
    return {
        "direct": direct,
        "direct_noshadow": surf.get("direct_noshadow", direct),  # without far shadows (fixtures only)
        "gi": surf["gi"] if "gi" in surf else torch.zeros_like(direct),  # indirect irradiance / pi, from lights
        "gi_sky": surf["gi_sky"] if "gi_sky" in surf else torch.zeros_like(direct),  # ... and from the sky
        **{k: surf[k] for k in ("gi_spec", "gi_spec_sky") if k in surf},  # probe radiance in the mirror direction
        "amb_diffuse": (1 - fc) * (1 - fr) * (1 - metal) * base,
        "amb_spec": (1 - fc) * (fr * surf["tint"] + (1 - fr) * metal * base) + fc,
        "hemi": surf["normal"][:, 2:3] * 0.5 + 0.5,
        "ao": torch.ones_like(n_v) if ao is None else ao,
        "emission": surf["emission"],
    }


def compose(comp: dict, params: ShadingParams) -> torch.Tensor:
    """Display-linear radiance (P, 3) from ``shade_components`` output; differentiable in the constants."""
    ref = comp["direct"]
    zero = torch.zeros_like(ref)
    sky, ground = _vec(params.ambient_sky, ref), _vec(params.ambient_ground, ref)
    amb = (ground + comp["hemi"] * (sky - ground)) * params.ambient  # RTX's uniform ambient light
    gi = (comp["gi"] * params.gi_scale + comp.get("gi_sky", zero) * params.sky_scale) * params.exposure
    ao = (1 - params.ao_strength * (1 - comp["ao"]))[:, None]
    if "gi_spec" in comp:  # glossy reflection of the probes' radiance
        gi_spec = (comp["gi_spec"] * params.gi_scale + comp.get("gi_spec_sky", zero) * params.sky_scale) * params.exposure
        spec = amb * params.spec_ambient + gi_spec * params.spec_env
    else:
        spec = (amb + gi) * params.spec_ambient
    return (comp["direct"] * params.exposure + ((amb + gi) * comp["amb_diffuse"] + spec * comp["amb_spec"]) * ao
            + comp["emission"] * params.exposure * params.emission_scale)


def shade(surf: dict, lights: dict, params: ShadingParams, view_dir: torch.Tensor,
          visibility: torch.Tensor | None, ao: torch.Tensor | None) -> torch.Tensor:
    """Display-linear radiance (P, 3) of P surface points."""
    return compose(shade_components(surf, lights, params, view_dir, visibility, ao), params)


_BLUR_KERNELS: dict = {}


def gaussian_blur(img: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur of an (H, W, C) image, edges replicated."""
    if sigma <= 0:
        return img
    C = img.shape[-1]
    key = (float(sigma), C, str(img.device), img.dtype)
    if key not in _BLUR_KERNELS:
        r = max(1, math.ceil(3 * sigma))
        x = torch.arange(-r, r + 1, dtype=img.dtype, device=img.device)
        k = torch.exp(-x * x / (2 * sigma * sigma))
        k = k / k.sum()
        _BLUR_KERNELS[key] = (r, k.view(1, 1, 1, -1).expand(C, 1, 1, -1).contiguous(),
                              k.view(1, 1, -1, 1).expand(C, 1, -1, 1).contiguous())
    r, kx, ky = _BLUR_KERNELS[key]
    t = img.permute(2, 0, 1)[None]
    t = F.conv2d(F.pad(t, (r, r, r, r), mode="replicate"), kx, groups=C)
    t = F.conv2d(t, ky, groups=C)
    return t[0].permute(1, 2, 0)


def tone_map(linear: torch.Tensor, params: ShadingParams) -> torch.Tensor:
    mapped = aces(linear * _vec(params.white_balance, linear))
    mapped = torch.where(mapped > 0, mapped.clamp(min=1e-6) ** params.tone_gamma, torch.zeros_like(mapped))
    return linear_to_srgb(mapped)
