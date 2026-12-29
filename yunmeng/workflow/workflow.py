# -*- encoding: utf-8 -*-
"""
Copyright (C) 2026, The YunmengEnvs Project Contributors. Welcome aboard YunmengEnvs!

Minimal configuration-to-execution workflow.
"""

import inspect
import random

import numpy as np

from yunmeng.compat import torch
from yunmeng.workflow.assembly import EstimatorBuilder, SimulatorBuilder
from yunmeng.workflow.config import Orchestrator

MAX_SEED = 2**32 - 1


def _matching_params(api_func, configs: dict) -> dict:
    """Return parameters accepted by a function signature."""
    parameters = inspect.signature(api_func).parameters.values()
    if any(item.kind == inspect.Parameter.VAR_KEYWORD for item in parameters):
        return dict(configs)
    names = {item.name for item in parameters}
    return {key: value for key, value in configs.items() if key in names}


def _apply_seed(seed):
    """Apply an optional execution seed."""
    if seed is None:
        return
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer or None.")
    if not 0 <= seed <= MAX_SEED:
        raise ValueError(f"seed must be between 0 and {MAX_SEED}.")
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


class Workflow:
    """Build and execute one task workflow."""

    def __init__(self, orchestrator: Orchestrator, seed: int = None):
        self._orchestrator = orchestrator
        self._seed = orchestrator.runtimes.get("seed") if seed is None else seed

    def run(self):
        """Execute the configured task."""
        _apply_seed(self._seed)

        if self._orchestrator.task_type == "simulation":
            return self._run_simulation()
        else:
            return self._run_estimation()

    def _run_simulation(self):
        """Run a simulation task."""
        scheduler = SimulatorBuilder().build(self._orchestrator)
        try:
            scheduler.initialize()
            kwargs = _matching_params(scheduler.run, self._orchestrator.runtimes)
            return scheduler.run(**kwargs)
        finally:
            scheduler.finish()

    def _run_estimation(self):
        """Run an estimation task."""
        builder = EstimatorBuilder()
        estimator, target, data, loss, names = builder.build(self._orchestrator)
        try:
            kwargs = _matching_params(estimator.fit, {"names": names})

            if (
                self._orchestrator.estimation.get("parameters")
                and "names" not in kwargs
            ):
                raise ValueError("Estimator does not support parameter selection.")
            return estimator.fit(target, data, loss, **kwargs)

        finally:
            builder.finish()
