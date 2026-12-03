"""What the robot has seen of the room.

A grid over the floor in the episode frame (the chassis frame where the episode started), filled from every head view
the skills look at, with the robot's own body left out. Each cell keeps what was seen in it: floor; something at the
base's height (LOW_BAND: legs, chairs, boxes); something at the upper body's height (HIGH_BAND: table tops), with the
lowest such height, which for a table is its top. Table tops are the connected cells of about one height. It also keeps
how high what stands in a cell reaches, as the latest view showed it, which the arm keeps clear of (SeenHeights).

approach plans the stance and the way on this instead of on the current view alone: earlier, most of its failures came
from what one view showed or did not (no table edge in view 29 times, the floor along the way out of the camera's view,
the robot's own arm taken for an obstacle).
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np

CELL_M = 0.05
EXTENT_M = 12.0  # the grid covers this far around where the episode started
FLOOR_MAX_Z = 0.12  # depth points this low are the floor (from about 2 m the floor reads up to 0.12 m off)
LOW_BAND = (0.15, 0.60)  # what the base would hit (from 0.15: from about 2 m the floor reads up to 0.12 m off)
HIGH_BAND = (0.60, 1.80)  # what the upper body and the arms would hit
MIN_HITS = 3  # depth points (over all views) before a cell counts as holding something
SURFACE_RANGE = (0.30, 1.20)  # heights a table top can have
SURFACE_TOL_M = 0.03  # cells of one table top lie within this of its height
SURFACE_MIN_CELLS = 6
# How far behind what stopped a line of sight the cells count as hidden from that view: a stance lies within the arm's
# reach of its target (0.9 m, reach.py), and a sight slanting 75 degrees from square to a wall (beyond which its depth
# is not a surface's: hand_look.SLANT_MAX_RAD) runs 0.9 / cos(75 deg) along the wall's back to get that far behind it
HIDDEN_BEYOND_M = 3.5
# The base's centre keeps these distances (the base reaches 0.35 m from its centre at the corners;
# in front of a table it may stand 0.33 m from the top's edge, the top passing above the base)
CLEAR_LOW_M = 0.36
CLEAR_HIGH_M = 0.30
MARGIN_M, MARGIN_COST = 0.20, 2.0  # ways keep this much more where they can, at up to this many times a cell's cost
# How high what stands in a cell reaches: of a view's points there, the third highest or the one with TOP_SHARE of them above
# it if that is lower (at least TOP_POINTS points: flying pixels at an outline are no height, and from 0.8 m a cell holds some
# 130 points), the latest view showing the cell counting (what was moved is gone). Above TOP_MAX_Z: something overhead, a
# shelf or a lamp, which the hand passes under.
TOP_POINTS, TOP_SHARE, TOP_MAX_Z = 3, 0.05, 1.3
HEIGHTS_X, HEIGHTS_Y = (-0.2, 1.2), (-1.0, 1.0)  # where the arm can get to around the base (chassis frame)


@dataclass
class SeenHeights:
    """How high what stands around the base reaches, in the chassis frame, for the arm planner (and its worker processes:
    small, and no more than this): a grid from `origin`, `cell` a side, -inf where nothing was seen. `margin`: what the
    hand keeps above it."""

    origin: np.ndarray
    cell: float
    tops: np.ndarray
    margin: float

    def clearance(self, points: np.ndarray) -> float:
        """How far the lowest of these points (N x 3, chassis frame) is above what stands under it; inf over nothing."""
        ij = np.floor((points[:, :2] - self.origin) / self.cell).astype(int)
        inside = (ij[:, 0] >= 0) & (ij[:, 0] < self.tops.shape[0]) & (ij[:, 1] >= 0) & (ij[:, 1] < self.tops.shape[1])
        if not inside.any():
            return float("inf")
        return float(np.min(points[inside, 2] - self.tops[ij[inside, 0], ij[inside, 1]]))


class SceneMap:
    def __init__(self, extent: float = EXTENT_M, cell: float = CELL_M) -> None:
        self.cell, self.extent = cell, extent
        self.n = int(round(2 * extent / cell))
        self.low = np.zeros((self.n, self.n), np.int32)  # depth points seen there at the base's height
        self.high = np.zeros((self.n, self.n), np.int32)  # ... at the upper body's height
        self.top = np.full((self.n, self.n), np.inf, np.float32)  # the lowest of those (a table's top)
        self.floor = np.zeros((self.n, self.n), np.int32)  # floor points seen there
        self.reach = np.full((self.n, self.n), -np.inf, np.float32)  # how high what stands there reaches, as last seen
        # ... and the highest any view of the run had it reach. `reach` is the last view's, for the arm that works next
        # to what it has just looked at; a view that shows a cell only in part (the floor under a table top, the foot of
        # a wall with its upper part out of the picture) puts it lower than what stands there. What may stand between a
        # stance and its target (open_between) is asked of views taken from elsewhere, some of them such.
        self.peak = np.full((self.n, self.n), -np.inf, np.float32)
        # The lowest height at which a camera's line of sight has passed over each cell on its way to what it showed
        # (integrate with the camera's place; inf where none has): space the run has seen through. A wall shows its
        # face and nothing passes it; over a table top the lines go on to what stands beyond. What may lie between a
        # stance and its target is asked of this (open_between)
        self.through = np.full((self.n, self.n), np.inf, np.float32)
        # ... and the highest at which a line of sight that stopped at something short of the cell would have crossed it
        # had it gone on (-inf where none): space the run looked towards and something stood in front of. What is
        # neither was never looked at (out of every view, or past where depth reaches)
        self.hidden = np.full((self.n, self.n), -np.inf, np.float32)
        self._cache: dict = {}

    # ------------------------------------------------------------------ cells
    def index(self, xy: np.ndarray) -> np.ndarray:
        """Grid indices (row = x, column = y) of episode-frame xy points, clipped to the grid."""
        ij = np.floor((np.asarray(xy, dtype=float)[..., :2] + self.extent) / self.cell).astype(int)
        return np.clip(ij, 0, self.n - 1)

    def centre(self, ij: np.ndarray) -> np.ndarray:
        return (np.asarray(ij, dtype=float) + 0.5) * self.cell - self.extent

    # ------------------------------------------------------------------ filling
    def integrate(self, points: np.ndarray, may_lower: bool = True, origin: np.ndarray | None = None) -> None:
        """Depth points of one view (N x 3, episode frame), the robot's own body already left out. may_lower False: with
        the arm out, what was left out or hidden with it may be the top of what stands there, so the view can only raise
        how high a cell reaches (a bottle's top within 0.2 m of the hand, and 0.87 m read 0.77 m).
        `origin`: where the camera stood (episode frame); with it, the cells each point was seen across are marked
        seen through at the height its line of sight passed them (through)."""
        pts = np.asarray(points, dtype=float)
        pts = pts[np.isfinite(pts).all(axis=1)]
        if not len(pts):
            return
        if origin is not None:
            self._see_through(np.asarray(origin, dtype=float)[:3], pts)
        z = pts[:, 2]
        for mask, grid in ((z < FLOOR_MAX_Z, self.floor),
                           ((z >= LOW_BAND[0]) & (z < LOW_BAND[1]), self.low),
                           ((z >= HIGH_BAND[0]) & (z < HIGH_BAND[1]), self.high)):
            if mask.any():
                ij = self.index(pts[mask])
                np.add.at(grid, (ij[:, 0], ij[:, 1]), 1)
        high = (z >= SURFACE_RANGE[0]) & (z < SURFACE_RANGE[1])
        if high.any():
            ij = self.index(pts[high])
            np.minimum.at(self.top, (ij[:, 0], ij[:, 1]), z[high].astype(np.float32))
        self._note_reach(pts[z < TOP_MAX_Z], may_lower)
        self._cache.clear()

    def _see_through(self, origin: np.ndarray, pts: np.ndarray) -> None:
        """The lines of sight from `origin` to `pts`: every cell one crosses, at the height it crosses it, into
        `through` (the lowest kept). A line is sampled once a cell's length along the floor; of lines closer together
        than half a cell where they end, one stands for the others (the map's own resolution)."""
        _, first = np.unique(np.floor(pts / np.array([self.cell / 2, self.cell / 2, self.cell])).astype(np.int64), axis=0,
                             return_index=True)  # one line per half cell of floor and cell of height where it ends
        ends = pts[first]
        d = ends - origin
        steps = np.maximum(np.ceil(np.hypot(d[:, 0], d[:, 1]) / self.cell).astype(np.int64), 1)
        ray = np.repeat(np.arange(len(ends)), steps)
        k = np.arange(int(steps.sum())) - np.repeat(np.cumsum(steps) - steps, steps)
        t = (k + 0.5) / steps[ray]
        ij = self.index(origin[:2] + d[ray, :2] * t[:, None])
        flat = ij[:, 0] * self.n + ij[:, 1]
        z = (origin[2] + d[ray, 2] * t).astype(np.float32)
        order = np.argsort(flat, kind="stable")
        flat, z = flat[order], z[order]
        starts = np.flatnonzero(np.r_[True, flat[1:] != flat[:-1]])
        cells = flat[starts]
        self.through.flat[cells] = np.minimum(self.through.flat[cells], np.minimum.reduceat(z, starts))
        # What each line would have crossed had it not stopped: on from where it ends, for HIDDEN_BEYOND_M along the
        # floor, while above the floor. Lines that end on the floor stopped at nothing
        stopped = ends[:, 2] >= FLOOR_MAX_Z
        ends, d = ends[stopped], d[stopped]
        if not len(ends):
            return
        length = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-6)
        steps = np.full(len(ends), int(np.ceil(HIDDEN_BEYOND_M / self.cell)), np.int64)
        ray = np.repeat(np.arange(len(ends)), steps)
        k = np.arange(int(steps.sum())) - np.repeat(np.cumsum(steps) - steps, steps)
        t = 1.0 + (k + 1.0) * self.cell / length[ray]
        z = (origin[2] + d[ray, 2] * t).astype(np.float32)
        above = z > 0.0
        ij = self.index(origin[:2] + d[ray[above], :2] * t[above, None])
        flat, z = ij[:, 0] * self.n + ij[:, 1], z[above]
        if not len(flat):
            return
        order = np.argsort(flat, kind="stable")
        flat, z = flat[order], z[order]
        starts = np.flatnonzero(np.r_[True, flat[1:] != flat[:-1]])
        cells = flat[starts]
        self.hidden.flat[cells] = np.maximum(self.hidden.flat[cells], np.maximum.reduceat(z, starts))

    def seen_through(self) -> np.ndarray:
        """`through`, a cell taking the lowest of its own and its neighbours': the lines of a view leave cells between
        them empty farther off, as its points do (known)."""
        if "through" not in self._cache:
            from scipy import ndimage

            self._cache["through"] = ndimage.minimum_filter(self.through, size=3, mode="nearest")
        return self._cache["through"]

    def hidden_from_view(self, ij: np.ndarray, heights: np.ndarray) -> np.ndarray:
        """Whether, at these cells (N x 2 indices) and heights, the run looked towards the place and something stood
        in front of it: not seen through at that height (a cell's lowest line of sight, or a neighbour's, passes above
        it or none passes), and below where a stopped line would have crossed it. Within the heights' SURFACE_TOL_M."""
        i, j = ij[:, 0], ij[:, 1]
        return (self.seen_through()[i, j] > heights + SURFACE_TOL_M) & (self.hidden[i, j] >= heights - SURFACE_TOL_M)

    def _note_reach(self, pts: np.ndarray, may_lower: bool = True) -> None:
        """How high what stands in each cell reaches, as this view shows it (TOP_POINTS, TOP_SHARE, TOP_MAX_Z)."""
        ij = self.index(pts)
        ids = ij[:, 0] * self.n + ij[:, 1]
        order = np.lexsort((-pts[:, 2], ids))
        ids, z = ids[order], pts[order, 2]
        starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]]) if len(ids) else np.zeros(0, int)
        counts = np.diff(np.r_[starts, len(ids)])
        rank = np.maximum(TOP_POINTS, np.ceil(TOP_SHARE * counts).astype(int))
        enough = counts >= TOP_POINTS
        cells, tops = ids[starts[enough]], z[starts[enough] + rank[enough] - 1]
        self.reach.flat[cells] = tops if may_lower else np.maximum(self.reach.flat[cells], tops)
        self.peak.flat[cells] = np.maximum(self.peak.flat[cells], tops)

    def stood_on(self, xy: np.ndarray, radius: float) -> None:
        """Where the base stands now: floor it has crossed, though the head camera never sees right under the robot."""
        ij = self.index(np.asarray(xy, dtype=float)[None])[0]
        r = int(np.ceil(radius / self.cell))
        i0, i1 = max(ij[0] - r, 0), min(ij[0] + r + 1, self.n)
        j0, j1 = max(ij[1] - r, 0), min(ij[1] + r + 1, self.n)
        ii, jj = np.mgrid[i0:i1, j0:j1]
        inside = np.hypot(*(self.centre(np.stack([ii, jj], -1)) - np.asarray(xy, dtype=float)[:2]).transpose(2, 0, 1)) \
            <= radius
        self.floor[ii[inside], jj[inside]] += MIN_HITS
        self.through[ii[inside], jj[inside]] = np.minimum(self.through[ii[inside], jj[inside]], 0.0)
        self._cache.clear()

    # ------------------------------------------------------------------ what is where
    def occupied(self) -> tuple[np.ndarray, np.ndarray]:
        """(low, high): cells holding something at the base's height, at the upper body's height."""
        if "occ" not in self._cache:
            self._cache["occ"] = (self.low >= MIN_HITS, self.high >= MIN_HITS)
        return self._cache["occ"]

    def known(self) -> np.ndarray:
        """Cells something was seen in (floor or not), or a neighbour of one: the depth points of a view leave cells
        between them empty farther off, and whatever stands in a cell gives points of its own."""
        if "known" not in self._cache:
            from scipy import ndimage

            self._cache["known"] = ndimage.binary_dilation((self.floor + self.low + self.high) > 0,
                                                           structure=np.ones((3, 3), bool))
        return self._cache["known"]

    def clearance(self) -> tuple[np.ndarray, np.ndarray]:
        """For every cell, how far (m) its centre is from the nearest cell holding something low, and high."""
        if "clear" not in self._cache:
            from scipy import ndimage

            low, high = self.occupied()
            self._cache["clear"] = tuple(
                (ndimage.distance_transform_edt(~occ) * self.cell if occ.any() else np.full(occ.shape, np.inf))
                for occ in (low, high))
        return self._cache["clear"]

    def free_for_base(self, xy: np.ndarray, slack: float = 0.0) -> np.ndarray:
        """Whether the base's centre may stand at these episode-frame points (clear of what it and the upper body
        would hit; `slack` less on each)."""
        low, high = self.clearance()
        ij = self.index(np.atleast_2d(xy))
        return (low[ij[:, 0], ij[:, 1]] >= CLEAR_LOW_M - slack) & (high[ij[:, 0], ij[:, 1]] >= CLEAR_HIGH_M - slack)

    def is_known(self, xy: np.ndarray) -> np.ndarray:
        ij = self.index(np.atleast_2d(xy))
        return self.known()[ij[:, 0], ij[:, 1]]

    def footprint_under(self, xyz: np.ndarray, below_m: float = 0.12) -> np.ndarray | None:
        """The cells covered by what an object with its bottom at `xyz` (episode frame) stands on, as a grid of bool; None
        where the map holds nothing it could stand on. Its top is where what stands in a cell reaches to about the
        object's bottom (at most `below_m` under it, as surface_under; by how high a cell reaches, not by its lowest
        point: at a table's edge the lowest point is what a view read under the edge), in the cells joined to those
        within 0.1 m of the object. The footprint is the convex hull of these (the training simulator's stances took a
        support by the hull of its points, r1pro/stances.table_edge_stance) with, of the cells next to it, those with
        nothing above the top: its edge as the grid has it. A wall the table stands against is not of it."""
        from scipy import ndimage
        from scipy.spatial import Delaunay, QhullError

        p = np.asarray(xyz, dtype=float)
        low, high = self.occupied()
        level = (low | high) & (self.peak >= p[2] - below_m) & (self.peak <= p[2] + SURFACE_TOL_M)
        labels, found = ndimage.label(level, structure=np.ones((3, 3)))
        i, j = self.index(p[None, :2])[0]
        reach_cells = int(np.ceil(0.1 / self.cell))
        near = labels[max(0, i - reach_cells):i + reach_cells + 1, max(0, j - reach_cells):j + reach_cells + 1]
        parts = np.unique(near[near > 0])
        if not found or not len(parts):
            return None
        inside = np.isin(labels, parts)
        cells = np.argwhere(inside)
        top = float(np.median(self.peak[inside])) + SURFACE_TOL_M
        try:
            hull = Delaunay(cells.astype(float))
            lo, hi = cells.min(axis=0), cells.max(axis=0) + 1
            box = np.stack(np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1]), indexing="ij"), -1).reshape(-1, 2)
            within = box[hull.find_simplex(box.astype(float)) >= 0]
            inside[within[:, 0], within[:, 1]] = True
        except (QhullError, ValueError):  # cells in one line: no more than themselves
            pass
        edge = ndimage.binary_dilation(inside, structure=np.ones((3, 3), bool)) & ~inside & (self.peak <= top)
        return inside | edge

    def open_between(self, stances: np.ndarray, target: np.ndarray, own: np.ndarray | None = None,
                     eye_z: float | None = None) -> np.ndarray:
        """For each of `stances` (where the base's centre would stand, episode xy): whether the way from there to
        `target` (episode xyz) is open. A stance is where the arm gets to the target and the camera sees it, and both
        go through what lies between the two. The training simulator's stances stood out from an edge of the support
        the object was on, facing it (r1pro/skills.approach), so nothing but that support lay between; this map's
        stances lie wherever the arm's reach has the target, and one may lie beyond something. Open means three things
        of the cells between the two:
          - nothing the map holds stands in them but the floor, what the target stands on (footprint_under) and the
            target itself (`own`: its points, episode frame; without them, its cell); for a target on the floor, what
            stands lower than its bottom is not in the way;
          - nothing stands above the line from the camera (`eye_z` over the stance; without it, a level line at the
            target's height) to the target, within the heights' SURFACE_TOL_M;
          - none of them is hidden from view along that line (hidden_from_view): a place the run looked towards, where
            its lines of sight stopped at something in front and none passed at the line's height. What the run has
            seen through is open; what it never looked towards (out of every view) may be open, and is gone to for a
            look, as before; what something stood in front of is not known to be open, and going nearer on this side
            of that thing will not show it. A map filled without the cameras' places (integrate without origin) has
            no such record.
        The third replaces three rules about what "stands taller than the object" (beside a wall, touching it,
        and for a thing taller than the map tells heights), each written after the base had driven round a wall for a
        spot beyond it: a cube at the corner of a table against a wall (1.8 m and 3.0 m), a
        cube touching the wall, a tripod in the corner 4 m down the corridor. Behind
        a wall every line of sight has stopped at its face; over a table top the lines go on to what stands beyond it,
        and its far side stays a place to stand."""
        from scipy import ndimage

        stances = np.atleast_2d(np.asarray(stances, dtype=float))[:, :2]
        t = np.asarray(target, dtype=float)
        low, high = self.occupied()
        stands = low | high
        measured = own is not None and len(own) >= 10
        bottom = float(np.percentile(np.asarray(own, dtype=float)[:, 2], 5)) if measured else float(t[2])
        its_top = float(t[2]) + max(float(t[2]) - bottom, 0.0) + SURFACE_TOL_M  # its middle, as far above its bottom again
        # the object itself: the cells its points fall in and those next to them (the readings at its outline), where
        # nothing stands above its top, and the cell it is in whatever else stands there
        mine = np.zeros(stands.shape, bool)
        if own is not None and len(own):
            ij = self.index(np.asarray(own, dtype=float)[:, :2])
            mine[ij[:, 0], ij[:, 1]] = True
        mine = ndimage.binary_dilation(mine, structure=np.ones((3, 3), bool)) & (self.peak <= its_top)
        here = self.index(t[None, :2])[0]
        mine[here[0], here[1]] = True
        support = self.footprint_under(np.array([t[0], t[1], bottom]))
        if support is not None:
            in_the_way = stands & ~support & ~mine
        else:
            in_the_way = stands & (self.peak > bottom + SURFACE_TOL_M) & ~mine
        out = np.ones(len(stances), bool)
        for k, p in enumerate(stances):
            n = max(2, int(np.ceil(float(np.linalg.norm(t[:2] - p)) / (self.cell / 2))) + 1)
            along = np.linspace(0.0, 1.0, n)
            ij = self.index(p + (t[:2] - p) * along[:, None])
            i, j = ij[:, 0], ij[:, 1]
            start = float(t[2]) if eye_z is None else float(eye_z)
            sight = start + (float(t[2]) - start) * along
            if in_the_way[i, j].any():
                out[k] = False
            elif eye_z is not None and ((self.peak[i, j] > sight + SURFACE_TOL_M) & ~mine[i, j]).any():
                out[k] = False
            elif (self.hidden_from_view(ij, sight) & ~mine[i, j]).any():
                out[k] = False
        return out

    def bare_floor(self, xy: np.ndarray) -> np.ndarray:
        """Whether these episode-frame points lie over floor that was seen with nothing standing on it: where a thing that
        rests on something above the floor cannot be."""
        low, high = self.occupied()
        ij = self.index(np.atleast_2d(xy))
        return self.known()[ij[:, 0], ij[:, 1]] & ~low[ij[:, 0], ij[:, 1]] & ~high[ij[:, 0], ij[:, 1]]

    def surfaces(self) -> list[dict]:
        """Table tops: connected cells whose lowest high point lies within SURFACE_TOL_M of one height; each as
        {"z": height, "cells": (K, 2) indices, "xy": (K, 2) cell centres}, largest first."""
        if "surfaces" not in self._cache:
            from scipy import ndimage

            # a top is flat: in its cells the lowest point at table height is also how high the cell reaches, as last
            # seen. (A wall, a cabinet's front or a bin seen from 0.30 m up had its "lowest point at table height" at
            # 0.30 m: of the 14 times search went "up to the table top" in a day, nine went to such a foot, most of
            # them behind the robot.)
            top = np.where((self.high >= MIN_HITS) & (self.reach - self.top <= SURFACE_TOL_M), self.top, np.inf)
            found = []
            done = np.zeros(top.shape, bool)
            seen = np.argwhere(np.isfinite(top))
            lo, hi = seen.min(axis=0) if len(seen) else (0, 0), seen.max(axis=0) + 1 if len(seen) else (0, 0)
            for z0 in np.arange(SURFACE_RANGE[0], SURFACE_RANGE[1], SURFACE_TOL_M):
                band = np.isfinite(top) & (np.abs(top - (z0 + SURFACE_TOL_M / 2)) <= SURFACE_TOL_M) & ~done
                labels, k = ndimage.label(band[lo[0]:hi[0], lo[1]:hi[1]], structure=np.ones((3, 3)))  # where it has points
                for lab in range(1, k + 1):
                    cells = np.argwhere(labels == lab) + lo
                    if len(cells) < SURFACE_MIN_CELLS:
                        continue
                    done[cells[:, 0], cells[:, 1]] = True
                    found.append({"z": float(np.median(top[cells[:, 0], cells[:, 1]])), "cells": cells,
                                  "xy": self.centre(cells)})
            self._cache["surfaces"] = sorted(found, key=lambda s: -len(s["cells"]))
        return self._cache["surfaces"]

    def surface_under(self, xyz: np.ndarray, below_m: float = 0.12) -> dict | None:
        """The table top an object at `xyz` (episode frame, its bottom's height) stands on: the surface with cells
        within 0.1 m of it, at most `below_m` under its bottom and not above it."""
        p = np.asarray(xyz, dtype=float)
        best = None
        for s in self.surfaces():
            if not (p[2] - below_m <= s["z"] <= p[2] + SURFACE_TOL_M):
                continue
            d = float(np.min(np.linalg.norm(s["xy"] - p[:2], axis=1)))
            if d <= 0.1 and (best is None or d < best[0]):
                best = (d, s)
        return None if best is None else best[1]

    def surface_z_under(self, xyz: np.ndarray, below_m: float = 0.12) -> float | None:
        """The height of surface_under(xyz), None without one."""
        surface = self.surface_under(xyz, below_m)
        return None if surface is None else float(surface["z"])

    def heights_around(self, pose: np.ndarray, margin: float) -> SeenHeights:
        """SeenHeights for a base at `pose` (x, y, yaw, episode frame), each cell also taking its neighbours': the hand's
        points are several centimetres apart, and a thing no wider than that passes between them otherwise."""
        from scipy import ndimage

        xs = np.arange(HEIGHTS_X[0], HEIGHTS_X[1], self.cell)
        ys = np.arange(HEIGHTS_Y[0], HEIGHTS_Y[1], self.cell)
        x, y = np.meshgrid(xs + self.cell / 2, ys + self.cell / 2, indexing="ij")
        c, s = np.cos(pose[2]), np.sin(pose[2])
        ij = self.index(np.stack([pose[0] + c * x - s * y, pose[1] + s * x + c * y], axis=-1))
        tops = ndimage.maximum_filter(self.reach[ij[..., 0], ij[..., 1]], size=3)
        return SeenHeights(np.array([xs[0], ys[0]]), self.cell, tops, float(margin))

    # ------------------------------------------------------------------ the way
    def path(self, start: np.ndarray, goal: np.ndarray, unknown_cost: float = 2.0) -> list[np.ndarray] | None:
        """Cell centres (episode frame) from start to goal through cells the base may cross (free_for_base),
        cheapest first (8-connected A*; unknown cells cost `unknown_cost` times as much: they are looked at before
        the base crosses them); the start's and the goal's cells always count as passable. None if no way."""
        low, high = self.clearance()
        passable = (low >= CLEAR_LOW_M) & (high >= CLEAR_HIGH_M)
        known = self.known()
        s, g = tuple(self.index(start)), tuple(self.index(goal))
        passable[s] = passable[g] = True
        weight = np.where(known, 1.0, unknown_cost)
        # dearer the nearer to what the base or the upper body must keep clear of: a way along the clearance's very
        # edge cannot be driven in long straight stretches (round a box, eight moves of 0.1-0.35 m)
        weight = weight + MARGIN_COST * (np.clip((CLEAR_LOW_M + MARGIN_M - low) / MARGIN_M, 0.0, 1.0)
                                         + np.clip((CLEAR_HIGH_M + MARGIN_M - high) / MARGIN_M, 0.0, 1.0))
        steps = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                 (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)]
        best = {s: 0.0}
        came: dict = {}
        todo = [(np.hypot(s[0] - g[0], s[1] - g[1]), 0.0, s)]
        while todo:
            _, cost, cur = heapq.heappop(todo)
            if cur == g:
                out = [cur]
                while out[-1] in came:
                    out.append(came[out[-1]])
                return [self.centre(np.array(c)) for c in reversed(out)]
            if cost > best.get(cur, np.inf):
                continue
            for di, dj, step in steps:
                nxt = (cur[0] + di, cur[1] + dj)
                if not (0 <= nxt[0] < self.n and 0 <= nxt[1] < self.n) or not passable[nxt]:
                    continue
                # a step across a corner only where both cells beside it may be crossed too: the straight line between
                # the two cell centres passes through one of them, and line_free asks every cell it passes (when
                # this way and that check answered one question two ways, a way whose first step the check
                # refused was planned again and again, "the way towards X is not clear (0.06 m along ...); the base
                # stays put 0.08 m from the stance": all 33 such calls of a sweep over 150 layouts and of two runs)
                if di and dj and not (passable[cur[0] + di, cur[1]] and passable[cur[0], cur[1] + dj]):
                    continue
                c = cost + step * weight[nxt]
                if c < best.get(nxt, np.inf):
                    best[nxt], came[nxt] = c, cur
                    heapq.heappush(todo, (c + np.hypot(nxt[0] - g[0], nxt[1] - g[1]), c, nxt))
        return None

    def step_out(self, at: np.ndarray) -> np.ndarray | None:
        """Where the base, standing at `at` nearer to something than it may (free_for_base false there), gets to where it
        may stand: the nearest such cell's centre that it reaches through cells each of which is no nearer to what is
        near than the one before it, and in a straight line the same, over floor the map has seen. So the base is at no
        time nearer to anything than it stands now. None where it may stand already, or no such way out is known.
        The base ends up so by the centimetres it stops off its target or by what a later view adds to the map; every
        way then began in a cell it may not cross, and every move was refused where it stood ("no free
        way from here" five times over; in one run, 0.34 m from a counter, "not free right ahead (0.05 m along, 0.34 m
        from something at the base's height)" for the rest of the run). It steps out without turning: its corners
        reach 0.35 m from its centre, which is what the clearance is for."""
        from collections import deque

        low, high = self.clearance()
        known = self.known()
        s = tuple(int(v) for v in self.index(np.asarray(at, dtype=float)[:2]))
        free = (low >= CLEAR_LOW_M) & (high >= CLEAR_HIGH_M)
        if free[s]:
            return None

        def no_nearer(nxt: tuple, cur: tuple) -> bool:
            return bool(low[nxt] >= min(low[cur], CLEAR_LOW_M) and high[nxt] >= min(high[cur], CLEAR_HIGH_M))

        todo, seen = deque([s]), {s}
        while todo:
            cur = todo.popleft()
            for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
                nxt = (cur[0] + di, cur[1] + dj)
                if not (0 <= nxt[0] < self.n and 0 <= nxt[1] < self.n) or nxt in seen or not known[nxt] \
                        or not no_nearer(nxt, cur):
                    continue
                seen.add(nxt)
                if not free[nxt]:
                    todo.append(nxt)
                    continue
                goal = self.centre(np.array(nxt))
                a = np.asarray(at, dtype=float)[:2]
                n = max(2, int(np.ceil(float(np.linalg.norm(goal - a)) / (self.cell / 2))) + 1)
                line = [tuple(int(v) for v in ij) for ij in self.index(a + (goal - a) * np.linspace(0.0, 1.0, n)[:, None])]
                if all(no_nearer(c, s) and known[c] for c in line):
                    return goal
        return None

    def why_stopped(self, a: np.ndarray, b: np.ndarray) -> str:
        """Why a straight drive from `a` towards `b` stops where line_free says: how far along, and whether the floor
        there was not seen or the base or the upper body would be too close to something (and how close)."""
        a, b = np.asarray(a, dtype=float)[:2], np.asarray(b, dtype=float)[:2]
        length = float(np.linalg.norm(b - a))
        n = max(2, int(np.ceil(length / (self.cell / 2))) + 1)
        pts = a + (b - a) * np.linspace(0.0, 1.0, n)[:, None]
        low, high = self.clearance()
        ij = self.index(pts)
        for k in range(1, n):
            lo, hi = float(low[ij[k, 0], ij[k, 1]]), float(high[ij[k, 0], ij[k, 1]])
            if lo < CLEAR_LOW_M:
                return f"{np.linalg.norm(pts[k] - a):.2f} m along, {lo:.2f} m from something at the base's height"
            if hi < CLEAR_HIGH_M:
                return f"{np.linalg.norm(pts[k] - a):.2f} m along, {hi:.2f} m from something at the arms' height"
            if not self.is_known(pts[k][None])[0]:
                return f"{np.linalg.norm(pts[k] - a):.2f} m along, floor not seen"
        return "clear"

    def line_free(self, a: np.ndarray, b: np.ndarray, known_only: bool = True) -> float:
        """How far (m) from `a` towards `b` the base may go in a straight line: cells it may cross, and (known_only)
        that have been seen."""
        a, b = np.asarray(a, dtype=float)[:2], np.asarray(b, dtype=float)[:2]
        length = float(np.linalg.norm(b - a))
        if length < 1e-6:
            return 0.0
        n = max(2, int(np.ceil(length / (self.cell / 2))) + 1)
        pts = a + (b - a) * np.linspace(0.0, 1.0, n)[:, None]
        ok = self.free_for_base(pts)
        if known_only:
            ok &= self.is_known(pts)
        ij, at = self.index(pts), self.index(a[None])[0]
        ok[(ij[:, 0] == at[0]) & (ij[:, 1] == at[1])] = True  # the cell the base stands in, all of it (as path takes that cell)
        bad = np.flatnonzero(~ok)
        return length if not len(bad) else float(np.linalg.norm(pts[bad[0] - 1] - a))
