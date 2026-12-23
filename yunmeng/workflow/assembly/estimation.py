# -*- encoding: utf-8 -*-
"""
Copyright (C) 2026, The YunmengEnvs Project Contributors. Welcome aboard YunmengEnvs!

Estimation model, estimator, loss, and observation assembly.
"""

import numpy as np

from yunmeng.setting import logger
from yunmeng.workflow.assembly.model import ModelAssembly, resolve_component
from yunmeng.workflow.config.parser import Orchestrator
from yunmeng.workflow.estimate.optimizer import TrajectorySet, ym_losses


class EstimatorBuilder:
    """Prepare an estimation call without introducing a Task wrapper."""

    def __init__(self):
        self._assembly = ModelAssembly()

    @property
    def model_instances(self) -> dict:
        """Return initialized models created by the latest build."""
        return self._assembly.model_instances

    def build(self, orchestrator: Orchestrator) -> tuple:
        """Return ``(estimator, target, data, loss, parameter_names)``."""
        self._assembly = ModelAssembly(orchestrator.models)
        config = orchestrator.estimation
        initialized = []
        try:
            # initialize all models.
            for model_id, model_config in self._assembly.configs.items():
                model = self._assembly.build_model(model_id, model_config)
                model.initialize()
                initialized.append(model)
                logger.info(f"Model '{model_id}' initialized.")

            # get the target.
            target = self._assembly.get(config["target"])
            if target is None:
                raise ValueError(
                    f"Estimation target '{config['target']}' is not built."
                )
            if not target.supports_gradients():
                logger.warning(
                    f"Target '{config['target']}' reports no gradient support; "
                    f"gradient estimators will reject it."
                )

            # get the estimator, loss, and data.
            estimator = self._named(config["estimator"], "estimator")
            loss = self._named(config["loss"], "loss")
            data = self._build_observations(config.get("data") or {})
            names = config.get("parameters") or target.parameter_names()
            return estimator, target, data, loss, names
        except Exception:
            self.finish_models(initialized)
            raise

    @staticmethod
    def finish_models(models):
        """Release initialized models after estimation completes or fails."""
        for model in models:
            finish = getattr(model, "finish", None)
            if callable(finish):
                finish()

    def finish(self):
        """Release all models owned by this builder."""
        self.finish_models(self.model_instances.values())

    @staticmethod
    def _named(config: dict, kind: str):
        name = config.get("type")
        if "." in str(name):
            raise ValueError(
                f"Invalid {kind} reference '{name}': use short registered names."
            )
        if kind == "estimator":
            cls = resolve_component(name, "estimator")
        else:
            cls = ym_losses.get(name)
            if cls is None:
                raise ValueError(
                    f"Unknown loss '{name}'. Registered: {sorted(ym_losses)}."
                )
        return cls(**(config.get("params") or {}))

    def _build_observations(self, config: dict) -> TrajectorySet:
        if "generated_by" in config:
            reference_id = config["generated_by"]
            reference = self._assembly.get(reference_id)
            if reference is None:
                raise ValueError(
                    f"Observation generator '{reference_id}' not in models."
                )
            steps = int(config.get("n_steps"))
            reference.reset()
            trajectory = np.asarray(reference.run(steps), dtype="float64")
            return TrajectorySet(
                times=np.arange(1, steps + 1) * float(config.get("dt", 1.0)),
                fields={config.get("field", "u"): trajectory},
            )
        if "from" in config:
            data = np.load(config["from"])
            return TrajectorySet(
                times=data["times"],
                fields={name: data[name] for name in config["variables"]},
            )
        return TrajectorySet(
            times=np.asarray(config["xs"], float),
            fields={config.get("field", "u"): np.asarray(config["ys"], float)},
        )
