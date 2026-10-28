"""A fitted scorer, saved to disk and callable on a dataset it has never seen.

The point of saving it is that "we found a relationship" and "we have a scorer"
are different claims. This module is the second one: load the file, hand it a
subset's features and its episode count, get a predicted skill back.

The model is in two parts, because dataset size dominates and has to be
separated from everything else:

    skill  =  a + b*ln(n)                      what the episode count alone buys
            + sum_j w_j * z_j                  what the properties add on top

``z_j`` is property ``j`` expressed as a deviation from what a subset of that
size would normally have -- each property gets its own ``c_j + d_j*ln(n)``
trend, and the residual is standardized. Without that step the properties would
re-deliver the size effect a second time, since a large subset's averaged
properties sit closer to the population mean by construction.

A prediction therefore comes with its two parts separated, and the caller is
expected to report them separately. What it does *not* come with is a per-
property attribution: the weights are fitted under real collinearity between
the properties (subset-level VIF 1.6-7.0 on the data this was fitted to) and
three of them carry the opposite sign to their own univariate correlation. The
model predicts; it does not apportion credit. ``explain`` returns the per-
property terms anyway, for inspection, with that warning attached.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

import numpy as np

ATTRIBUTION_WARNING = (
    "per-property terms are not effect sizes: the properties are collinear at "
    "the subset level and three weights disagree in sign with their own "
    "univariate correlation"
)


@dataclass
class DatasetScorer:
    """Predict a policy's held-out skill from the dataset it will train on."""

    properties: list[str]
    size: tuple[float, float]
    trend: dict[str, tuple[float, float]]
    centre: dict[str, float]
    scale: dict[str, float]
    weights: dict[str, float]
    alpha: float
    record: dict = field(default_factory=dict)

    # ---------------------------------------------------------------- fitting
    @classmethod
    def fit(cls, frame, properties, *, target="val_skill", count="n_episodes",
            alpha=1.0, record=None) -> "DatasetScorer":
        """Fit both parts from a table of one row per trained policy."""
        log_count = np.log(np.asarray(frame[count], dtype=float))
        y = np.asarray(frame[target], dtype=float)

        slope, intercept = np.polyfit(log_count, y, 1)
        residual_target = y - (intercept + slope * log_count)

        trend, columns = {}, []
        for name in properties:
            values = np.asarray(frame[name], dtype=float)
            d, c = np.polyfit(log_count, values, 1)
            trend[name] = (float(c), float(d))
            columns.append(values - (c + d * log_count))

        # An empty property list is the size-only baseline, not a mistake: it is
        # the model the properties have to beat, so it has to be fittable here.
        if columns:
            matrix = np.column_stack(columns)
            centre = matrix.mean(axis=0)
            scale = np.where(matrix.std(axis=0, ddof=0) < 1e-12, 1.0,
                             matrix.std(axis=0, ddof=0))
            standard = (matrix - centre) / scale
            weights = np.linalg.solve(
                standard.T @ standard + alpha * np.eye(len(properties)),
                standard.T @ residual_target)
        else:
            centre = scale = weights = np.zeros(0)

        return cls(
            properties=list(properties),
            size=(float(intercept), float(slope)),
            trend=trend,
            centre={n: float(v) for n, v in zip(properties, centre)},
            scale={n: float(v) for n, v in zip(properties, scale)},
            weights={n: float(v) for n, v in zip(properties, weights)},
            alpha=float(alpha),
            record=dict(record or {}),
        )

    # ------------------------------------------------------------ prediction
    def _standardized(self, values: Mapping[str, float], n_episodes: int) -> dict:
        missing = [n for n in self.properties if n not in values]
        if missing:
            raise KeyError(f"missing properties: {missing}")
        if n_episodes < 1:
            raise ValueError("n_episodes must be at least 1")
        log_count = float(np.log(n_episodes))
        out = {}
        for name in self.properties:
            c, d = self.trend[name]
            expected = c + d * log_count
            out[name] = (float(values[name]) - expected - self.centre[name]) / self.scale[name]
        return out

    def predict(self, values: Mapping[str, float], n_episodes: int) -> dict:
        """Predicted skill, with the size part and the property part separated."""
        intercept, slope = self.size
        from_size = intercept + slope * float(np.log(n_episodes))
        standard = self._standardized(values, n_episodes)
        from_properties = sum(self.weights[n] * standard[n] for n in self.properties)
        return {
            "skill": from_size + from_properties,
            "from_size": from_size,
            "from_properties": from_properties,
            "n_episodes": n_episodes,
        }

    def explain(self, values: Mapping[str, float], n_episodes: int) -> dict:
        """``predict``, plus each property's term. Read the warning it carries."""
        standard = self._standardized(values, n_episodes)
        out = self.predict(values, n_episodes)
        out["terms"] = {n: self.weights[n] * standard[n] for n in self.properties}
        out["standardized"] = standard
        out["warning"] = ATTRIBUTION_WARNING
        return out

    # ------------------------------------------------------------ on-disk form
    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "properties": self.properties,
            "size": {"intercept": self.size[0], "slope_log_n": self.size[1]},
            "trend": {n: {"intercept": c, "slope_log_n": d}
                      for n, (c, d) in self.trend.items()},
            "centre": self.centre,
            "scale": self.scale,
            "weights": self.weights,
            "alpha": self.alpha,
            "record": self.record,
            "attribution_warning": ATTRIBUTION_WARNING,
        }, indent=2) + "\n")
        return path

    @classmethod
    def load(cls, path) -> "DatasetScorer":
        payload = json.loads(Path(path).read_text())
        return cls(
            properties=list(payload["properties"]),
            size=(payload["size"]["intercept"], payload["size"]["slope_log_n"]),
            trend={n: (v["intercept"], v["slope_log_n"])
                   for n, v in payload["trend"].items()},
            centre=dict(payload["centre"]),
            scale=dict(payload["scale"]),
            weights=dict(payload["weights"]),
            alpha=float(payload["alpha"]),
            record=dict(payload.get("record", {})),
        )
