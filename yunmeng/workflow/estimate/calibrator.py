# -*- encoding: utf-8 -*-
"""
Copyright (C) 2026, The YunmengEnvs Contributors. Welcome aboard YunmengEnvs!

Dynamically Dimensioned Search calibration.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from yunmeng.numerics.algos import ym_register
from yunmeng.setting import logger
from yunmeng.standard.capabilities import EstimationResult, IEstimable, IEstimator


@ym_register("estimator")
class Calibrator(IEstimator):
    """Dynamically Dimensioned Search calibrator.

    Args:
        max_evals: Total objective evaluation budget, including the initial point.
        r: Perturbation size in normalized parameter space.
        seed: Independent NumPy generator seed.
        x0: Optional initial parameter vector in physical units.
    """

    def __init__(
        self,
        max_evals: int = 5000,
        r: float = 0.2,
        seed: int = None,
        x0: np.ndarray = None,
    ):
        if max_evals < 10:
            raise ValueError("max_evals must be >= 10.")
        if not 0.0 < r < 1.0:
            raise ValueError("DDS perturbation r must be in (0, 1).")
        self._max_evals = int(max_evals)
        self._r = float(r)
        self._rng = np.random.default_rng(seed)
        self._x0 = x0

    @classmethod
    def get_name(cls) -> str:
        return "Calibrator"

    def fit(
        self,
        target: IEstimable,
        data: Any,
        loss: Callable[[Any, Any], float],
        names: list[str] = None,
    ) -> EstimationResult:
        """Minimize the loss using the current parameter and contracts."""
        # collect estimable parameters and bounds
        if not isinstance(target, IEstimable):
            raise TypeError(
                f"{type(target).__name__} is not IEstimable; "
                "mix the estimation contract into the model first."
            )
        names = names or target.parameter_names()
        lower, upper = target.parameter_bounds(names)
        lower = np.asarray(lower, dtype=float)
        upper = np.asarray(upper, dtype=float)
        if not names:
            raise ValueError("No estimable parameters selected.")
        span = upper - lower
        if np.any(~np.isfinite(span)) or np.any(span <= 0):
            raise ValueError("DDS requires finite, non-zero parameter spans.")

        # initialize the search
        initial = (
            np.asarray(self._x0, dtype=float)
            if self._x0 is not None
            else np.asarray(target.get_parameters(names), dtype=float)
        )
        z_best = np.clip((initial - lower) / span, 0.0, 1.0)
        steps = len(data.times())

        # evaluate the initial point
        f_best = self._objective(z_best, lower, span, names, target, data, loss, steps)
        result = EstimationResult(history=[{"eval": 0, "objective": f_best}])
        logger.info(f"Calibrator: initial objective={f_best:.6g}, d={len(names)}.")

        # perform DDS
        for index in range(1, self._max_evals):
            probability = 1.0 - np.log(index) / np.log(self._max_evals)
            dimensions = self._rng.random(len(names)) < probability
            if not dimensions.any():
                dimensions[self._rng.integers(len(names))] = True
            z_new = z_best.copy()
            z_new[dimensions] += self._rng.normal(0.0, self._r, size=dimensions.sum())
            z_new = np.where(z_new < 0.0, -z_new, z_new)
            z_new = np.where(z_new > 1.0, 2.0 - z_new, z_new)
            z_new = np.clip(z_new, 0.0, 1.0)
            f_new = self._objective(
                z_new, lower, span, names, target, data, loss, steps
            )
            if f_new < f_best:
                z_best, f_best = z_new, f_new
                result.history.append({"eval": index, "objective": f_best})

        # finalize the search
        best = lower + z_best * span
        target.set_parameters(best, names)
        target.reset()

        # return the result
        result.parameters = dict(zip(names, map(float, best)))
        result.metrics["best_objective"] = float(f_best)
        result.converged = True
        result.message = (
            f"DDS finished: {self._max_evals} evals, best objective={f_best:.6g}."
        )
        logger.info(result.message)
        return result

    def evaluate(self, target: IEstimable, data, loss=None, **kwargs) -> dict:
        """Evaluate the current target."""
        target.reset()
        simulated = target.run(len(data.times()))
        if loss is None:
            return {}
        return {"objective": float(loss(simulated, data))}

    @staticmethod
    def _objective(z, lower, span, names, target, data, loss, steps) -> float:
        target.set_parameters(lower + z * span, names)
        target.reset()
        simulated = target.run(steps)
        return float(loss(simulated, data))
