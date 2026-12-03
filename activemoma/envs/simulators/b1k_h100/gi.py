"""Static diffuse global illumination for the pbr renderer: a grid of irradiance probes baked once per stage.

RTX lights B1K houses largely indirectly: ceiling lights bounce off walls and floors, and daylight from the
dome light enters through window openings. Each probe of a regular grid sees the static geometry through a
small cube map; the renderer shades those texels (direct light with shadows, sky, then a second bounce from
the first-pass probes) and the probe keeps the incoming light as order-2 spherical harmonics (irradiance,
Ramamoorthi & Hanrahan 2001) plus the cube map's distances. A shaded point blends its 8 surrounding probes,
dropping probes inside geometry, probes that cannot see it (behind a wall) and probes behind its surface.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

# Cosine-lobe convolution of SH bands 0, 1, 2.
_A = (math.pi, 2 * math.pi / 3, 2 * math.pi / 3, 2 * math.pi / 3, math.pi / 4, math.pi / 4, math.pi / 4,
      math.pi / 4, math.pi / 4)


def sh_basis(d: torch.Tensor) -> torch.Tensor:
    """Real SH basis up to band 2 of unit directions (..., 3) -> (..., 9)."""
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    return torch.stack([
        torch.full_like(x, 0.282095), 0.488603 * y, 0.488603 * z, 0.488603 * x,
        1.092548 * x * y, 1.092548 * y * z, 0.315392 * (3 * z * z - 1), 1.092548 * x * z,
        0.546274 * (x * x - y * y)], dim=-1)


def sh_irradiance(coeffs: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    """Irradiance (..., 3) at unit normals (..., 3) from radiance SH coefficients (..., 9, 3)."""
    a = torch.tensor(_A, dtype=n.dtype, device=n.device)
    return ((sh_basis(n) * a)[..., None] * coeffs).sum(-2).clamp(min=0)


def sh_radiance(coeffs: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """Radiance (..., C) from directions d (..., 3), from radiance SH coefficients (..., 9, C); band-limited, so
    blurry, as a very rough reflection."""
    return (sh_basis(d)[..., None] * coeffs).sum(-2).clamp(min=0)


def cube_texels(views: torch.Tensor, res: int) -> tuple[torch.Tensor, torch.Tensor]:
    """World directions (6, R, R, 3) and solid angles (6, R, R) of cube-map texels, rows bottom-up as nvdiffrast
    writes them. ``views`` are the per-face rotations of shading._face_views (rows: right, up, -forward)."""
    c = (torch.arange(res, dtype=torch.float32, device=views.device) * 2 + 1) / res - 1
    y, x = torch.meshgrid(c, c, indexing="ij")
    local = torch.stack([x, y, -torch.ones_like(x)], dim=-1)  # camera frame, -z forward
    dirs = torch.einsum("hwk,fkc->fhwc", local, views)
    solid = (2.0 / res) ** 2 / (x * x + y * y + 1) ** 1.5
    return F.normalize(dirs, dim=-1), solid.expand(6, res, res)


def cube_lookup(maps: torch.Tensor, idx: torch.Tensor, d: torch.Tensor, bilinear: bool = False) -> torch.Tensor:
    """Value of cube map ``idx`` of maps (N, 6, R, R) along directions d (..., 3); idx is (...). Nearest texel, or
    bilinear within the face."""
    from activemoma.envs.simulators.b1k_h100.shading import face_coords

    R = maps.shape[-1]
    flat = maps.reshape(-1)
    face, x, y = face_coords(d)
    base = (idx * 6 + face) * R * R
    if not bilinear:
        i = ((x * 0.5 + 0.5) * R).long().clamp(0, R - 1)
        j = ((y * 0.5 + 0.5) * R).long().clamp(0, R - 1)
        return flat[base + j * R + i]
    u = ((x * 0.5 + 0.5) * R - 0.5).clamp(0, R - 1)
    v = ((y * 0.5 + 0.5) * R - 0.5).clamp(0, R - 1)
    u0, v0 = u.floor().long().clamp(max=R - 2), v.floor().long().clamp(max=R - 2)
    fu, fv = u - u0, v - v0

    def tap(du, dv):
        return flat[base + (v0 + dv) * R + u0 + du]

    return (tap(0, 0) * (1 - fu) + tap(1, 0) * fu) * (1 - fv) + (tap(0, 1) * (1 - fu) + tap(1, 1) * fu) * fv


class ProbeGrid:
    """Baked probes on a regular grid. sh: (N, 9, C) radiance SH; dist: (N, 6, R, R) distance cube maps;
    valid: (N,) bool. Probe k sits at origin + spacing * (ix, iy, iz) with k = (ix * ny + iy) * nz + iz."""

    def __init__(self, origin, spacing: float, dims, sh, dist, valid, views):
        self.origin, self.spacing, self.dims = origin, float(spacing), tuple(int(n) for n in dims)
        self.sh, self.dist, self.valid, self.views = sh, dist, valid, views
        nx, ny, nz = self.dims
        ix, iy, iz = torch.meshgrid(*(torch.arange(n, device=origin.device) for n in self.dims), indexing="ij")
        self.positions = origin + spacing * torch.stack([ix, iy, iz], dim=-1).reshape(-1, 3).float()
        self.mean_sh = (sh * valid[:, None, None]).sum(0) / valid.sum().clamp(min=1)

    def state(self) -> dict:
        return {"origin": self.origin.cpu(), "spacing": self.spacing, "dims": self.dims, "sh": self.sh.cpu(),
                "dist": self.dist.half().cpu(), "valid": self.valid.cpu()}

    @classmethod
    def from_state(cls, state: dict, views: torch.Tensor) -> ProbeGrid:
        dev = views.device
        return cls(state["origin"].to(dev), state["spacing"], state["dims"], state["sh"].to(dev),
                   state["dist"].float().to(dev), state["valid"].to(dev), views)

    def irradiance(self, pos: torch.Tensor, nrm: torch.Tensor, normal_bias: float = 0.1, tol: float = 0.25,
                   chunk: int = 1 << 18) -> torch.Tensor:
        """Irradiance (P, C) at points with unit normals, blended from the 8 surrounding probes."""
        return self._blend(pos, nrm, None, normal_bias, tol, chunk)

    def radiance(self, pos: torch.Tensor, nrm: torch.Tensor, dirs: torch.Tensor, normal_bias: float = 0.1,
                 tol: float = 0.25, chunk: int = 1 << 18) -> torch.Tensor:
        """Radiance (P, C) arriving at points (unit normals nrm) from directions dirs (P, 3), from the same probes."""
        return self._blend(pos, nrm, dirs, normal_bias, tol, chunk)

    def _blend(self, pos, nrm, dirs, normal_bias, tol, chunk):
        out = torch.empty(len(pos), self.sh.shape[-1], dtype=pos.dtype, device=pos.device)
        for s in range(0, len(pos), chunk):
            d = None if dirs is None else dirs[s:s + chunk]
            out[s:s + chunk] = self._probe_blend(pos[s:s + chunk], nrm[s:s + chunk], d, normal_bias, tol)
        return out

    def _probe_blend(self, pos, nrm, dirs, normal_bias, tol):
        nx, ny, nz = self.dims
        dims = torch.tensor(self.dims, device=pos.device)
        p = pos + nrm * normal_bias
        g = (p - self.origin) / self.spacing
        base = torch.minimum(g.floor().long().clamp(min=0), (dims - 2).clamp(min=0))
        f = (g - base).clamp(0, 1)
        corners = torch.tensor([[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)], device=pos.device)
        cell = (base[:, None] + corners[None]).minimum(dims - 1)  # (P, 8, 3)
        idx = (cell[..., 0] * ny + cell[..., 1]) * nz + cell[..., 2]
        w = torch.where(corners[None].bool(), f[:, None], 1 - f[:, None]).prod(-1)  # trilinear
        to_probe = self.positions[idx] - p[:, None]
        dist = to_probe.norm(dim=-1)
        seen = cube_lookup(self.dist, idx, -to_probe, bilinear=True)  # what the probe sees towards the point
        # Soft, distance-relative test: a probe's coarse depth map must not draw sharp edges across surfaces.
        visible = torch.sigmoid((seen + tol - dist) / (0.05 + 0.15 * dist))
        facing = ((F.normalize(to_probe, dim=-1) * nrm[:, None]).sum(-1) * 0.5 + 0.5) ** 2 + 0.05
        w = w * self.valid[idx] * visible * facing + 1e-6 * self.valid[idx]
        total = w.sum(-1, keepdim=True)
        if dirs is None:
            e = (w[..., None] * sh_irradiance(self.sh[idx], nrm[:, None].expand(-1, 8, -1))).sum(1)
            fallback = sh_irradiance(self.mean_sh, nrm)
        else:
            e = (w[..., None] * sh_radiance(self.sh[idx], dirs[:, None].expand(-1, 8, -1))).sum(1)
            fallback = sh_radiance(self.mean_sh, dirs)
        return torch.where(total > 1e-4, e / total.clamp(min=1e-12), fallback)
