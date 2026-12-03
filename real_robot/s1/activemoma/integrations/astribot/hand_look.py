"""Where the head camera sees the open gripper, against where the robot reports it.

A grasp is aimed where the arm's model has the object: where the camera sees it less what camera and arm model disagree
on (skills.py, _camera_offset). A run that learns that offset only from where what it put down came to rest makes
its first pick by the camera alone (in one run four grasps closed on nothing at a 5 cm cube, 4-5 cm off), and uses
what it learnt at one place at the next (in another, 1 cm apart between two grasps 0.4 m apart). The camera
sees the gripper itself over the object before it goes down; this
reads the offset off that view, there and then.

What is read. The open gripper's shape is known in the end effector's frame (activemoma_astribot.json ee_frame,
gripper_points_in_ee): its fingers' outer faces, how wide a finger is, where the fingers end and the base begins. With the
depth points round where the robot reports the gripper laid out in that frame,
  - along the fingers' opening (the frame's x), the outermost of them on the camera's side is that finger's outer face:
    nothing of the gripper lies farther out, and its base ends `inner` inside that face;
  - across the finger (the frame's z), the points less than `inner` inside that face are the finger alone, and the
    middle of their extent is the finger's middle, however much of its length the camera sees.
Each is how far the camera has the gripper off the robot's report along one axis: a sample of the offset along that axis'
level part, as a held or landed object gives one along the fingers' opening (Measured.add_along).

What is not. Along the fingers (the frame's y, up and down for a grasp from above) the corner points say too little of
the gripper's shape to read anything. An axis the line of sight runs along is read from the depth image more than from
where in the picture the finger lies, and the depth of the dark gripper is doubtful (DEPTH_DOUBT_M): left out when that
doubt would move the sample by more than one sample's scatter. So a look from straight above reads both axes, one from
the side only the axis across the line of sight (recorded views: both at 15 degrees from straight above,
one at 41).

What it checks, to say nothing instead of something wrong: the finger as wide as it is (hidden in part behind the wrist
or a cable, or something else standing there, it is not); none of its points at the view's edge; enough of them; and
what it reads no farther off the robot's report than the camera has the hand off the arm's model at all (`most`: the
size of that offset as past runs bound it, and one sample's scatter). In one run, the gripper over a cube on
the plate with the other cube beside it: -7.1 cm along the fingers' opening and +4.1 cm across the finger, when every
other look that day read -0.6 to -1.8 and -2.0 to -3.2 cm; two samples later the run's offset stood at 8.4 cm.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# A surface slanting more than this from square to the line of sight gives depth that smears along it (the outline of
# what stands in front of something else): a pixel whose depth differs from a neighbour's by more than such a slant
# makes it, and the depth image's unit, is not taken as a point of a surface
SLANT_MAX_RAD, DEPTH_UNIT_M = np.radians(75.0), 0.001
EDGE_SHARE = 0.02  # where an extent ends: this share of its points left beyond (stray ones at an outline)
MIN_POINTS = 30  # depth points before something counts as seen (as skills.MIN_POINTS)
# How far the depth of the dark gripper may read off: the table read 0.742 m with the factory depth calibration and 0.72 m
# with the fitted one (activemoma_astribot.json, ee_frame source), on a bright surface seen square on
DEPTH_DOUBT_M = 0.02


@dataclass(frozen=True)
class OpenGripper:
    """The open gripper in the end effector's frame, from its corner points (closed fingertips, open fingertips' outer
    edges, the base's far corners): the fingers open along x, lie along y from `tip` up to `base`, and are
    2 * `half_width` wide along z; their outer faces at x `low` and `high`; the base ends `inner` inside those."""

    low: float
    high: float
    half_width: float
    tip: float
    base: float
    inner: float

    @classmethod
    def of(cls, corners: np.ndarray) -> "OpenGripper":
        c = np.asarray(corners, dtype=float)
        low, high = float(c[:, 0].min()), float(c[:, 0].max())
        outer = c[np.isclose(c[:, 0], low) | np.isclose(c[:, 0], high)]
        top = c[np.isclose(c[:, 1], c[:, 1].max())]
        return cls(low, high, float(np.abs(outer[:, 2]).max()), float(c[:, 1].min()), float(c[:, 1].max()),
                   float(min(high - top[:, 0].max(), top[:, 0].min() - low)))

    @property
    def middle(self) -> float:
        return (self.low + self.high) / 2.0

    @property
    def half_span(self) -> float:
        return (self.high - self.low) / 2.0


@dataclass
class HandLook:
    """What a look at the gripper read: `samples`, (level unit direction in the chassis frame, how far the camera has the
    gripper off the robot's report along it, m) for each axis read; `note`, in words for the log; `read`, the numbers
    behind it."""

    samples: list[tuple[np.ndarray, float]] = field(default_factory=list)
    note: str = ""
    read: dict = field(default_factory=dict)


def _surface(depth: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Pixels whose depth is a surface's: within what a slant of SLANT_MAX_RAD makes between neighbours (and the depth
    image's unit) of all four of theirs."""
    valid = np.isfinite(depth) & (depth > 0)
    d = np.where(valid, depth, np.nan)
    step = np.zeros(depth.shape)
    pad = np.pad(d, 1, constant_values=np.nan)
    for dv, du in ((0, 1), (2, 1), (1, 0), (1, 2)):
        diff = np.abs(pad[dv:dv + depth.shape[0], du:du + depth.shape[1]] - d)
        step = np.maximum(step, np.where(np.isfinite(diff), diff, np.inf))
    with np.errstate(invalid="ignore"):
        return valid & (step <= DEPTH_UNIT_M + d * np.tan(SLANT_MAX_RAD) / float(k[0, 0]))


def seen_gripper(depth: np.ndarray, k: np.ndarray, world_t_camera: np.ndarray, ee_position: np.ndarray,
                 ee_rotation: np.ndarray, shape: OpenGripper, scatter: float,
                 edge_px: np.ndarray | None = None, edge_min_px: float = 0.0, most: float | None = None,
                 expected: np.ndarray | None = None, within: float | None = None) -> HandLook:
    """How far the camera has the open gripper off where the robot reports it (module docstring). `depth`, `k`,
    `world_t_camera`: the view; `ee_position`, `ee_rotation` (3x3): the end effector as the robot reports it, in the
    camera pose's frame; `scatter`: how far one sample lies off the offset (measured.SCATTER); `edge_px`: each pixel's
    distance to where the view ends (skills.view_edge_distance), points within `edge_min_px` of it being at its edge;
    `most`: how far the camera can have the gripper off the robot's report at all (None: not checked); `expected`: how
    far it has it off as calibrated (chassis xy; skills._camera_offset's start), with `within`, how far a look of the
    gripper lies off that: then what is read is checked against the calibration along each level axis instead (an axis
    more up and down than level against `most` as before, the calibration saying nothing of heights)."""
    cam = np.asarray(world_t_camera, dtype=float)
    rot, origin = np.asarray(ee_rotation, dtype=float), np.asarray(ee_position, dtype=float)
    eye = (cam[:3, 3] - origin) @ rot  # the camera in the end effector's frame
    side = 1.0 if eye[0] >= shape.middle else -1.0
    face = shape.high if side > 0 else shape.low
    reach = shape.half_span  # as far out as a finger's face is from the gripper's middle: no farther off than that
    lo = np.array([min(shape.middle, face + side * reach), shape.tip - reach, -shape.half_width - reach])
    hi = np.array([max(shape.middle, face + side * reach), shape.base + reach, shape.half_width + reach])
    box = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    in_cam = (box @ rot.T + origin - cam[:3, 3]) @ cam[:3, :3]
    look = HandLook()
    if np.any(in_cam[:, 2] <= 0.05):
        look.note = "the gripper is not in front of the camera"
        return look
    u = k[0, 0] * in_cam[:, 0] / in_cam[:, 2] + k[0, 2]
    v = k[1, 1] * in_cam[:, 1] / in_cam[:, 2] + k[1, 2]
    u0, u1 = int(max(np.floor(u.min()), 0)), int(min(np.ceil(u.max()) + 1, depth.shape[1]))
    v0, v1 = int(max(np.floor(v.min()), 0)), int(min(np.ceil(v.max()) + 1, depth.shape[0]))
    if u1 - u0 < 3 or v1 - v0 < 3:
        look.note = "the gripper is out of the camera's view"
        return look
    patch = np.asarray(depth[v0:v1, u0:u1], dtype=float)
    pv, pu = np.nonzero(_surface(patch, k))
    z = patch[pv, pu]
    pu, pv = pu + u0, pv + v0
    points = np.stack([(pu - k[0, 2]) * z / k[0, 0], (pv - k[1, 2]) * z / k[1, 1], z], axis=1) @ cam[:3, :3].T + cam[:3, 3]
    local = (points - origin) @ rot
    inside = np.all((local >= lo) & (local <= hi), axis=1)
    local, pu, pv = local[inside], pu[inside], pv[inside]
    look.read["points"] = int(len(local))
    if len(local) < MIN_POINTS:
        look.note = f"{len(local)} depth points round the gripper, too few to tell it"
        return look
    # The finger's outer face: the outermost point with MIN_POINTS more within the finger's own depth inside it is on the
    # finger (stray points beyond it have no such company), and of those the one with EDGE_SHARE of them beyond it is
    # its face. The finger's own depth: `inner`, less one sample's scatter, to stay that clear of the base's corner
    depth_in = shape.inner - scatter
    if depth_in <= 0.0:
        look.note = "the gripper's base ends too close inside its fingers' faces to tell a finger from it"
        return look
    out = side * (local[:, 0] - shape.middle)
    order = np.sort(out)[::-1]
    company = np.searchsorted(-order, -(order - depth_in), side="right") - np.arange(len(order))
    first = np.flatnonzero(company >= MIN_POINTS)
    if not len(first):
        look.note = "no finger told among the depth points round the gripper"
        return look
    start = float(order[first[0]])
    ext = float(np.quantile(out[(out <= start) & (out >= start - depth_in)], 1.0 - EDGE_SHARE))
    finger = (out <= start) & (out >= ext - depth_in)
    zs = local[finger, 2]
    z_lo, z_hi = (float(q) for q in np.quantile(zs, [EDGE_SHARE, 1.0 - EDGE_SHARE]))
    width = z_hi - z_lo
    look.read.update(side=int(side), finger_points=int(finger.sum()), width=width,
                     along=shape.middle + side * ext - face, across=(z_lo + z_hi) / 2.0)
    if abs(width - 2.0 * shape.half_width) > scatter:
        look.note = (f"the finger on the camera's side reads {width * 100:.1f} cm wide, not the {200 * shape.half_width:.1f}"
                     " cm it is: hidden in part, or something else there")
        return look
    if edge_px is not None and float(edge_px[pv[finger], pu[finger]].min()) <= edge_min_px:
        look.note = "the finger on the camera's side lies at the view's edge"
        return look
    if expected is not None and within is not None:
        # Against the calibration: a look of the gripper lies within `within` of it along each level axis. In one run,
        # with the wrist between the camera and the fingers three looks read 3 to 4 cm off what 61 looks of that
        # day agree on within 1.5 cm in nine of ten, and the hand went down that far off the cube
        for axis, value, name in ((0, look.read["along"], "along the fingers' opening"),
                                  (2, look.read["across"], "across the finger")):
            direction = rot[:, axis]
            level = direction[:2] @ np.asarray(expected, dtype=float)[:2]
            if float(np.linalg.norm(direction[:2])) >= abs(float(direction[2])):
                off, bound, what = float(value) - float(level), within, "as calibrated"
            else:
                off, bound, what = float(value), most, "at all"
            if bound is not None and abs(off) > bound:
                look.note = (f"what stands there lies {look.read['along'] * 100:+.1f} cm along the fingers' opening and "
                             f"{look.read['across'] * 100:+.1f} cm across the finger from where the robot reports the "
                             f"gripper, {name} {abs(off) * 100:.1f} cm off where the camera has the hand {what} "
                             f"({bound * 100:.1f} cm at most): not read as the gripper")
                return look
    elif most is not None and max(abs(float(look.read["along"])), abs(float(look.read["across"]))) > most:
        look.note = (f"what stands there lies {look.read['along'] * 100:+.1f} cm along the fingers' opening and "
                     f"{look.read['across'] * 100:+.1f} cm across the finger from where the robot reports the gripper, farther "
                     f"than the camera has the hand off the arm's model ({most * 100:.1f} cm at most): not the gripper")
        return look
    middle = local[finger].mean(axis=0)
    sight = middle - eye
    sight = sight / float(np.linalg.norm(sight))
    look.read["sight"] = sight
    notes = []
    for axis, value, name in ((0, look.read["along"], "along the fingers' opening"),
                              (2, look.read["across"], "across the finger")):
        direction = rot[:, axis]
        level = float(np.linalg.norm(direction[:2]))
        if level < abs(float(direction[2])):
            notes.append(f"{name} runs more up and down than level")
        elif abs(float(sight[axis])) * DEPTH_DOUBT_M > scatter:
            notes.append(f"{name} lies too much along the line of sight ({abs(float(sight[axis])):.2f} of it)")
        else:
            look.samples.append((direction[:2] / level, float(value) / level))
            notes.append(f"{name} {value * 100:+.1f} cm")
    look.note = "; ".join(notes)
    return look


def aimed_by(aim: np.ndarray, samples: list[tuple[np.ndarray, float]]) -> np.ndarray:
    """`aim` (chassis xy, an estimate of the offset) made to agree with these samples of it along what they measure,
    and left as it is across that: the nearest point to it that does."""
    aim = np.asarray(aim, dtype=float)[:2].copy()
    if not samples:
        return aim
    u = np.array([s[0] for s in samples], dtype=float)
    m = np.array([s[1] for s in samples], dtype=float)
    return aim + np.linalg.pinv(u) @ (m - u @ aim)
