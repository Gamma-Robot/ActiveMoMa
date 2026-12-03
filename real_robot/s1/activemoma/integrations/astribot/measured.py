"""What a run measures of its own errors.

Each kind keeps the run's own samples (absolute values). Until a kind has MIN_SAMPLES of them, the prior from past runs'
logs stands in, and while it has fewer the larger of the two counts. Margins that several independent errors add up to
combine their bounds as the root of the sum of squares (Measured.margin).

An error that has a direction as well keeps its samples as vectors too, each measuring it along one direction only
(Measured.add_along), and gives one estimate of it from them (Measured.centre): how far the head camera sees things off
where the arm's model has them (camera_hand_m; skills.py, AstribotSkillApi._offset_sample).
"""

from __future__ import annotations

import numpy as np

# The 90th percentile of each kind in past runs' logs, the prior until the run has its own:
PRIORS = {
    "base_pos_m": 0.037,  # chassis odometry against the move asked, per base move (39 moves)
    "base_yaw_rad": 0.021,  # the same, heading (1.2 deg)
    "arm_end_m": 0.030,  # the hand against where an arm move sent it (the robot side's "stopped short": p90 3.0 cm, 20 moves)
    "model_hand_m": 0.010,  # the arm model's hand (from the reported joints and torso) against the reported hand: never over
    #                         the 2 cm the planner checks for in any run
    "camera_hand_m": 0.040,  # the hand as the head camera sees it against the arm model (2-5 cm in our fits); its size
    #                          stays this prior: the run's samples (add_along) each see it along one direction only
    "landing_m": 0.030,  # where a released object landed against where it was aimed (no real place measured it yet)
    "head_rad": 0.050,  # the head against the pan and tilt it was sent to (445 moves)
}
QUANTILE = 0.9  # the bound each kind gives: one in ten may be over it
MIN_SAMPLES = 3  # the run's own samples before its quantile replaces the prior
# How far one sample of an error with a direction lies off the error itself, along its own direction (Measured.centre: it
# decides whether a direction the samples hardly see is estimated, against how large the error is, bound()). Not yet
# measured in a run (2-4 places a run, about as many samples as the two directions take); from past logs:
SCATTER = {
    "camera_hand_m": 0.010,  # fits at three hand poses, chassis x -3.6 to -5.1 cm, within 0.75 cm of their
    #                          middle; a landing about 1 cm off the fingers as seen, once that offset was taken off
}


class Measured:
    """The run's own errors by kind (PRIORS), with bounds from them, and for errors with a direction one estimate."""

    def __init__(self, priors: dict[str, float] | None = None) -> None:
        self.priors = dict(PRIORS if priors is None else priors)
        self.samples: dict[str, list[float]] = {kind: [] for kind in self.priors}
        # kind -> (unit direction, the error along it): samples that measure an error along one direction each
        self.along: dict[str, list[tuple[np.ndarray, float]]] = {}
        # kind -> (the error as calibrated, xy; how far a sample lies off that, QUANTILE of the calibration's own samples):
        # what the run's directed samples are read against (start_from, centre)
        self.start: dict[str, tuple[np.ndarray, float]] = {}

    def start_from(self, kind: str, vector: np.ndarray, left: float) -> None:
        """A calibration of an error with a direction: `vector` (xy) is the estimate before the run has measured anything,
        and the run's samples (add_along) say how far the error is off it where they were taken; `left`, how far the
        calibration's own samples lay off it (their QUANTILE), is the size of what a run may find on top."""
        self.start[kind] = (np.asarray(vector, dtype=float)[:2].copy(), float(left))

    def add(self, kind: str, value: float) -> None:
        if value is None or not np.isfinite(value):
            return
        self.samples.setdefault(kind, []).append(abs(float(value)))

    def add_along(self, kind: str, vector: np.ndarray, direction: np.ndarray) -> float | None:
        """A sample of an error with a direction (xy: the first two of `vector`) that measures it along `direction` only:
        its component there joins the kind's directed samples (centre). Not the kind's own samples (bound): a component
        is no more than the error's size, and less when the error lies across that direction (grasps that open sideways
        see nothing of an offset forward, the larger part in our fits), and margins that take the bound (the robot's
        own arm in the image, a look in the hand believed) would shrink below the error. Returns that component; None, and
        nothing kept, when either is not finite or the direction has no length."""
        u, v = np.asarray(direction, dtype=float)[:2], np.asarray(vector, dtype=float)[:2]
        length = float(np.linalg.norm(u))
        if not (np.all(np.isfinite(u)) and np.all(np.isfinite(v)) and length > 0.0):
            return None
        u = u / length
        value = float(u @ v)
        self.along.setdefault(kind, []).append((u, value))
        return value

    def centre(self, kind: str) -> np.ndarray:
        """One estimate of `kind` (xy) from its directed samples; zero without any. Each sample says what the error is
        along its own direction and nothing about it across. How well the samples together measure it along any
        direction is how many samples' worth they are there (the sum of their directions' outer products): the direction
        they measure least is estimated once that pins the error down there to less than its own size, its standard error
        (SCATTER over the root of that worth) under bound(); otherwise the estimate stays zero across the better one, as
        from samples along nearly one direction what lies across would be mostly their noise (two at 15 degrees put five
        times it there; two at 72 degrees, 1.2 times). In the directions it keeps, the estimate is what leaves the least
        sum of absolute differences from what the samples measured, the median where they measure one direction: a
        landing that slid, or an object seen in part, counts no more than any other sample once there are three. With
        fewer than MIN_SAMPLES samples it is no larger than the prior: one that slid could be all there is, and past runs
        bound how large the error is (as bound() keeps margins up to the prior until then).

        With a calibration to start from (start_from) the estimate is the calibration until the run has MIN_SAMPLES
        samples (as a bound stays the prior until then: the calibration rests on many more than one or two), and from
        then on the calibration and, on top, the same estimate of what the samples leave over it, its size what the
        calibration's own samples left: across what the run measured, the calibration stands."""
        rows = self.along.get(kind, [])
        start, left = self.start.get(kind, (None, None))
        if start is not None and len(rows) < MIN_SAMPLES:
            return start.copy()
        if not rows:
            return np.zeros(2)
        u = np.array([r[0] for r in rows])
        m = np.array([r[1] for r in rows])
        if start is not None:  # what the samples leave over the calibration, estimated as below and put on top of it
            m = m - u @ start
        strength, axes = np.linalg.eigh(u.T @ u)  # ascending
        size = self.bound(kind) if start is None else left
        d = None
        if size > 0.0 and strength[0] >= max((SCATTER.get(kind, 0.0) / size) ** 2, 1e-6):  # both directions measured
            d = _least_absolute(u, m)
        if d is None:  # only the better measured one
            axis = axes[:, 1]
            c = u @ axis
            ok = np.abs(c) > 1e-9
            d = _weighted_median(m[ok] / c[ok], np.abs(c[ok])) * axis
        prior, length = self.priors.get(kind), float(np.linalg.norm(d))
        if len(rows) < MIN_SAMPLES and prior and length > prior:
            d = d * (prior / length)
        return d if start is None else start + d

    def bound(self, kind: str) -> float:
        """The QUANTILE of the run's samples of `kind`; with fewer than MIN_SAMPLES, the larger of that and the prior."""
        own = self.samples.get(kind, [])
        prior = self.priors.get(kind, 0.0)
        if not own:
            return prior
        q = float(np.quantile(own, QUANTILE))
        return q if len(own) >= MIN_SAMPLES else max(q, prior)

    def margin(self, *kinds: str) -> float:
        """What independent errors of these kinds add up to: the root of the sum of their bounds' squares."""
        return float(np.sqrt(sum(self.bound(k) ** 2 for k in kinds)))

    def summary(self) -> str:
        """One line for the run's log: each kind's bound now and how many of the run's own samples it rests on, and for
        an error with a direction its estimate (centre)."""
        parts = []
        for kind in self.priors:
            unit, scale = ("cm", 100.0) if kind.endswith("_m") else ("rad", 1.0)
            n = len(self.samples.get(kind, []))
            parts.append(f"{kind[: kind.rfind('_')]} {self.bound(kind) * scale:.{1 if unit == 'cm' else 3}f} {unit}"
                         + (f" ({n})" if n else " (prior)")
                         + (f" at {(np.round(self.centre(kind) * scale, 1) + 0.0).tolist()} {unit}"
                            if self.along.get(kind) or kind in self.start else ""))
        return "; ".join(parts)


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """The value with no more than half the weight on either side of it; midway between two when half falls between."""
    order = np.argsort(values)
    v, w = np.asarray(values, dtype=float)[order], np.asarray(weights, dtype=float)[order]
    cum = np.cumsum(w)
    half = cum[-1] / 2.0
    k = int(np.searchsorted(cum, half * (1.0 - 1e-9)))
    if k + 1 < len(v) and cum[k] <= half * (1.0 + 1e-9):
        return float((v[k] + v[k + 1]) / 2.0)
    return float(v[k])


def _least_absolute(u: np.ndarray, m: np.ndarray) -> np.ndarray | None:
    """The xy leaving the least sum of |m_i - u_i . d| (u_i unit directions): such a d lies where the lines of two samples
    cross, so each crossing is tried; the mean of those leaving the same least sum (all of them leave it, as all of a
    median's interval does). None when no two directions cross."""
    best, at = np.inf, []
    for i in range(len(m)):
        for j in range(i + 1, len(m)):
            pair = np.array([u[i], u[j]])
            if abs(float(np.linalg.det(pair))) < 1e-6:
                continue
            d = np.linalg.solve(pair, np.array([m[i], m[j]]))
            cost = float(np.abs(m - u @ d).sum())
            if cost < best - 1e-12:
                best, at = cost, [d]
            elif cost <= best + 1e-12:
                at.append(d)
    return np.mean(at, axis=0) if at else None
