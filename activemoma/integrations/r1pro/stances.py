"""Candidate base stances for manipulating an object.

Two generators, matching the stance rules of the two oracles:

- ``ring_stances``: for a free-standing object (soda can on the floor), points on rings around it,
  measured from the direction of the robot. The soda oracle's rule is the 0.7 m, 0 degree point.
- ``edge_stances``: for an object on a support (radio on a table), points off the support edge
  closest to the object. The radio oracle's rule (``get_navigation_pose``) is standoff 0.3 m, shift 0.

Every stance faces the object.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np

RING_DISTS = (0.5, 0.65, 0.8)
RING_ANGLES_DEG = (-45.0, 0.0, 45.0)
EDGE_STANDOFFS = (0.2, 0.3, 0.45)
EDGE_SHIFTS = (-0.25, 0.0, 0.25)


@dataclasses.dataclass(frozen=True)
class Stance:
    x: float
    y: float
    yaw: float  # radians, facing the object
    dist: float  # metres from the object (ring) or out from the support edge (edge)
    offset: float  # ring: approach angle in degrees from the robot's direction; edge: shift along the edge, m
    kind: str  # "ring" or "edge"
    side: int = 0  # edge: 0 the support edge closest to the object, 1 the closest one facing another way, ...

    def describe(self) -> str:
        if self.kind == "ring":
            side = "straight on" if abs(self.offset) < 1e-6 else f"{abs(self.offset):.0f} deg to the {'left' if self.offset > 0 else 'right'}"
            return f"{self.dist:.2f} m from the object, approaching {side}"
        along = "at the closest point" if abs(self.offset) < 1e-6 else f"{abs(self.offset):.2f} m {'left' if self.offset > 0 else 'right'} along the edge"
        edge = "the support edge" if self.side == 0 else "another side of the support"
        return f"{self.dist:.2f} m out from {edge}, {along}"


def _facing(x: float, y: float, target_xy: np.ndarray) -> float:
    return math.atan2(target_xy[1] - y, target_xy[0] - x)


def ring_stance(target_xyz: np.ndarray, robot_xy: np.ndarray, dist: float, angle_deg: float) -> Stance:
    """Stance ``dist`` m from a free-standing object; angle 0 is on the line from the object to the robot.

    With dist 0.7 and angle 0 this is the soda-can oracle's stance.
    """
    t = np.asarray(target_xyz, dtype=float)[:2]
    phi = math.atan2(robot_xy[1] - t[1], robot_xy[0] - t[0]) + math.radians(angle_deg)
    x, y = t[0] + dist * math.cos(phi), t[1] + dist * math.sin(phi)
    return Stance(x, y, _facing(x, y, t), dist, angle_deg, "ring")


def ring_stances(
    target_xyz: np.ndarray, robot_xy: np.ndarray, dists=RING_DISTS, angles_deg=RING_ANGLES_DEG
) -> list[Stance]:
    return [ring_stance(target_xyz, robot_xy, d, a) for a in angles_deg for d in dists]


def table_edge_stance(P_support: np.ndarray, P_object: np.ndarray, standoff: float, shift: float,
                      side: int = 0) -> Stance:
    """Stance ``standoff`` m out from a support edge, slid ``shift`` m along it. Side 0 is the edge closest to the
    object; side 1 the closest edge facing another way (outward directions over 45 degrees apart: hull edges along
    one side of a cabinet count once), and so on. A mousetrap 1 cm nearer a cabinet's back edge, against the wall,
    put every side-0 stance in the wall (setting_mousetraps instance 26).

    With standoff 0.3, shift 0 and side 0 this is activemoma.integrations.r1pro.utils.get_navigation_pose.
    """
    from scipy.spatial import ConvexHull

    obj_xy = np.median(np.asarray(P_object), axis=0)[:2]
    pts = np.asarray(P_support)[:, :2]
    poly = pts[ConvexHull(pts).vertices]
    center = poly.mean(axis=0)
    edges = []
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        ab = b - a
        t = np.clip(np.dot(obj_xy - a, ab) / (np.dot(ab, ab) + 1e-8), 0.0, 1.0)
        cp = a + t * ab
        edge = ab / (np.linalg.norm(ab) + 1e-8)
        outward = np.array([-edge[1], edge[0]])
        if np.dot(outward, center - cp) > 0:
            outward = -outward
        edges.append((float(np.linalg.norm(cp - obj_xy)), cp, edge, outward))
    edges.sort(key=lambda e: e[0])
    sides = []
    for e in edges:
        if all(float(np.dot(e[3], s[3])) < math.cos(math.radians(45.0)) for s in sides):
            sides.append(e)
    _, cp, edge, outward = sides[min(side, len(sides) - 1)]
    x, y = cp + outward * standoff + edge * shift
    return Stance(float(x), float(y), _facing(x, y, obj_xy), standoff, shift, "edge", min(side, len(sides) - 1))


def edge_stances(P_support, P_object, standoffs=EDGE_STANDOFFS, shifts=EDGE_SHIFTS) -> list[Stance]:
    return [table_edge_stance(P_support, P_object, s, h) for h in shifts for s in standoffs]
