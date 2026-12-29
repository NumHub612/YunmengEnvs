# -*- encoding: utf-8 -*-
from __future__ import annotations

import json
import subprocess
import sys
from argparse import Namespace

import numpy as np
import pytest

from app import YunmengEnvsApp
from yunmeng.numerics.fields import get_backend
from yunmeng.numerics.grids import Grid1D
from yunmeng.solutions.commons.dataset import quantity_of
from yunmeng.solutions.commons.models import BaseModel
from yunmeng.solvers.HybCorrectionSv import (
    HybCorrectorSolver,
    HybDiffusionSolverConfig,
)
from yunmeng.solvers.commons.boundaries import DirichletBC
from yunmeng.solvers.commons.inits import PrescribedIC
from yunmeng.standard.capabilities import IEstimable, ParamMeta
from yunmeng.standard.solution import (
    CouplingKinds,
    DivergenceAction,
    IModelCallback,
    ModelMeta,
)
from yunmeng.standard.supports import Region
from yunmeng.standard.types import ElementType
from yunmeng.workflow import Orchestrator, Workflow
from yunmeng.workflow.assembly import SimulatorBuilder
from yunmeng.workflow.assembly.model import resolve_component
from yunmeng.workflow.config import ConfigError
from yunmeng.workflow.config.loader import load_yaml
from yunmeng.workflow.estimate import Calibrator, TrajectoryMSELoss, TrajectorySet


class SmokeModel(BaseModel):
    initialized = 0
    updates = 0
    finished = 0

    @classmethod
    def get_meta(cls):
        return ModelMeta(description="Workflow smoke model")

    @classmethod
    def get_name(cls):
        return "SmokeModel"

    def __init__(self, config):
        super().__init__(config["id"])
        self._done_immediately = config.get("custom", {}).get("done", True)

    def _do_initialize(self):
        type(self).initialized += 1

    def _do_finish(self):
        type(self).finished += 1

    def _do_update(self, inquirers=None):
        type(self).updates += 1
        if self._done_immediately:
            self.mark_done()


class TrainingModel(SmokeModel):
    """Real Torch hybrid solver exposed through a minimal test model adapter."""

    def __init__(self, config):
        super().__init__(config)
        grid = Grid1D(0.0, 1.0, 8)
        grid.add_region(Region("left", ElementType.CELL, np.array([0])))
        grid.add_region(Region("right", ElementType.CELL, np.array([7])))
        self.solver = HybCorrectorSolver(
            "training",
            grid,
            HybDiffusionSolverConfig(
                dt=0.01,
                end_time=0.02,
                nu=0.008,
                hidden=4,
                device="cpu",
            ),
            get_backend("torch", device="cpu"),
        )
        centers = grid.cell_centers()[0].reshape(-1)
        initial = np.exp(-((centers - 0.5) ** 2) / (2 * 0.1**2))
        self.solver.add_ic(PrescribedIC("ic-u", "u", initial))
        self.solver.add_bc(DirichletBC("bc-left", "u", grid.get_region("left"), 0.0))
        self.solver.add_bc(DirichletBC("bc-right", "u", grid.get_region("right"), 0.0))
        self.solver.initialize()

    def supports_gradients(self):
        return True

    def parameter_names(self):
        return self.solver.parameter_names()

    def get_parameters(self, names=None):
        return self.solver.get_parameters(names)

    def set_parameters(self, values, names=None):
        self.solver.set_parameters(values, names)

    def reset(self):
        self.solver.reset()

    def run(self, n_steps):
        return self.solver.run(n_steps)

    def train(self):
        self.solver.train()

    def eval(self):
        self.solver.eval()


class DDSModel(SmokeModel, IEstimable):
    """Synthetic two-parameter calibration target used for DDS verification."""

    def __init__(self, config):
        super().__init__(config)
        self._values = {"nu": 0.0, "bias": 0.0}
        self.reset_count = 0

    def parameter_metas(self):
        return [
            ParamMeta("nu", bounds=(0.0, 5.0)),
            ParamMeta("bias", bounds=(-2.0, 2.0)),
        ]

    def get_parameters(self, names=None):
        names = names or self.parameter_names()
        return np.asarray([self._values[name] for name in names])

    def set_parameters(self, values, names=None):
        names = names or self.parameter_names()
        for name, value in zip(names, values):
            self._values[name] = float(value)

    def supports_gradients(self):
        return False

    def reset(self):
        self.reset_count += 1

    def run(self, n_steps):
        value = self._values["nu"] + self._values["bias"]
        return np.full((n_steps, 1), value)


class SourceModel(SmokeModel):
    def __init__(self, config):
        super().__init__(config)
        self._output = self.create_output(quantity_of("u"))

    def _do_update(self, inquirers=None):
        self._output.set_values([1.0, 2.0, 3.0])
        self.mark_done()


class TargetModel(SmokeModel):
    last_received = None

    def __init__(self, config):
        super().__init__(config)
        self._input = self.create_input(quantity_of("u"))
        self.received = None

    def _do_update(self, inquirers=None):
        self.received = self._input.pull().copy()
        type(self).last_received = self.received
        self.mark_done()


class CallbackStub(IModelCallback):
    """Minimal ID-addressable callback used by configuration tests."""

    def __init__(self, callback_id: str, prefix: str = ""):
        self._id = callback_id
        self._prefix = prefix

    @property
    def id(self) -> str:
        return self._id

    def on_event(self, event, model, context):
        return None


def write_model(path, model_type, custom=None):
    path.write_text(
        json.dumps(
            {
                "schema_version": "0.1",
                "type": model_type,
                "time": {"start": 0.0, "end": 1.0, "step": 0.1},
                "space": {"type": "scalar", "params": {}},
                "custom": custom or {},
            }
        ),
        encoding="utf-8",
    )


def write_task(path, task, models, run=None, estimation=None, links=None):
    path.write_text(
        json.dumps(
            {
                "schema_version": "0.1",
                "experiment": "workflow-test",
                "task": task,
                "run": run or {},
                "estimation": estimation,
                "models": models,
                "links": links or {},
            }
        ),
        encoding="utf-8",
    )


def estimation_config(estimator, data=None):
    return {
        "target": "target",
        "estimator": estimator,
        "loss": {"type": "mse", "params": {"variable": "u"}},
        "data": data or {"xs": [0.1], "ys": [[1.0]], "field": "u"},
    }


def test_workflow_simulation_initializes_once_and_respects_max_steps(tmp_path):
    SmokeModel.initialized = 0
    SmokeModel.updates = 0
    SmokeModel.finished = 0
    model_type = f"{SmokeModel.__module__}.SmokeModel"
    write_model(tmp_path / "model.yml", model_type, {"done": False})
    config = tmp_path / "scenario.yml"
    write_task(
        config,
        "simulation",
        {"demo": {"from": "model.yml"}},
        run={"max_steps": 2},
    )

    result = Workflow(Orchestrator(Namespace(config=str(config)))).run()

    assert result == []
    assert SmokeModel.initialized == 1
    assert SmokeModel.updates == 2
    assert SmokeModel.finished == 1


def test_application_runs_without_git_or_provenance_collection(tmp_path, monkeypatch):
    model_type = f"{SmokeModel.__module__}.SmokeModel"
    write_model(tmp_path / "model.yml", model_type)
    write_task(tmp_path / "scenario.yml", "simulation", {"demo": {"from": "model.yml"}})

    def fail_git(*args, **kwargs):
        raise AssertionError("Default workflow must not invoke Git.")

    monkeypatch.setattr(subprocess, "run", fail_git)
    monkeypatch.setattr(sys, "argv", ["app.py", str(tmp_path / "scenario.yml")])
    app = YunmengEnvsApp()
    app.prologue()
    app.run()

    assert app.result == []


def test_workflow_supports_real_torch_training(tmp_path):
    """Run one real hybrid-solver training epoch through YAML and Workflow."""
    model_type = f"{TrainingModel.__module__}.TrainingModel"
    write_model(tmp_path / "model.yml", model_type)
    config = tmp_path / "training.yml"
    write_task(
        config,
        "estimation",
        {"target": {"from": "model.yml"}},
        run={"seed": 0},
        estimation=estimation_config(
            {
                "type": "GradientTrainer",
                "params": {
                    "epochs": 1,
                    "n_steps": 2,
                    "val_fraction": 0.5,
                    "patience": 1,
                },
            },
            data={"xs": [0.01, 0.02], "ys": [[0.0] * 8, [0.0] * 8]},
        ),
    )

    result = Workflow(Orchestrator(Namespace(config=str(config)))).run()

    assert len(result.history) == 1
    assert np.isfinite(result.history[0]["loss"])
    assert result.parameters


def test_dds_supports_single_parameter_calibration():
    target = DDSModel({"id": "target"})
    data = TrajectorySet(times=[1.0, 2.0], fields={"u": np.full((2, 1), 2.0)})

    result = Calibrator(max_evals=20, seed=0).fit(
        target,
        data,
        TrajectoryMSELoss("u"),
        names=["nu"],
    )

    assert result.converged
    assert 0.0 <= result.parameters["nu"] <= 5.0
    assert result.metrics["best_objective"] <= result.history[0]["objective"]
    assert target.reset_count == 21


def test_workflow_supports_multi_parameter_dds(tmp_path):
    model_type = f"{DDSModel.__module__}.DDSModel"
    write_model(tmp_path / "model.yml", model_type)
    config = tmp_path / "calibration.yml"
    write_task(
        config,
        "estimation",
        {"target": {"from": "model.yml"}},
        estimation=estimation_config(
            {"type": "Calibrator", "params": {"max_evals": 20, "seed": 0}},
            data={"xs": [1.0, 2.0], "ys": [[3.0], [3.0]]},
        ),
    )

    result = Workflow(Orchestrator(Namespace(config=str(config)))).run()

    assert result.converged
    assert set(result.parameters) == {"nu", "bias"}
    assert 0.0 <= result.parameters["nu"] <= 5.0
    assert -2.0 <= result.parameters["bias"] <= 2.0
    assert result.metrics["best_objective"] <= result.history[0]["objective"]


def test_workflow_preserves_pull_links_and_adapters(tmp_path):
    source_type = f"{SourceModel.__module__}.SourceModel"
    target_type = f"{TargetModel.__module__}.TargetModel"
    write_model(tmp_path / "source.yml", source_type)
    write_model(tmp_path / "target.yml", target_type)
    config = tmp_path / "coupled.yml"
    write_task(
        config,
        "simulation",
        {
            "source": {"from": "source.yml"},
            "target": {"from": "target.yml"},
        },
        links={
            "source_to_target": {
                "source": {"model": "source", "item": "u"},
                "target": {"model": "target", "item": "u"},
                "adapters": [{"type": "index", "params": {"index": 0}}],
            }
        },
    )

    assert Workflow(Orchestrator(Namespace(config=str(config)))).run() == []
    np.testing.assert_array_equal(TargetModel.last_received, [1.0])


def test_nested_yaml_references_and_cycle_detection(tmp_path):
    model_type = f"{SmokeModel.__module__}.SmokeModel"
    write_model(tmp_path / "model.yml", model_type)
    (tmp_path / "models.yml").write_text(
        json.dumps({"demo": {"from": "model.yml"}}), encoding="utf-8"
    )
    (tmp_path / "models_ref.yml").write_text(
        json.dumps({"from": "models.yml"}), encoding="utf-8"
    )
    config = tmp_path / "scenario.yml"
    config.write_text(
        json.dumps(
            {
                "schema_version": "0.1",
                "task": "simulation",
                "models": {"from": "models_ref.yml"},
            }
        ),
        encoding="utf-8",
    )

    orchestrator = Orchestrator(Namespace(config=str(config)))
    assert orchestrator.models["demo"]["type"] == model_type

    first = tmp_path / "first.yml"
    second = tmp_path / "second.yml"
    first.write_text('{"from": "second.yml"}', encoding="utf-8")
    second.write_text('{"from": "first.yml"}', encoding="utf-8")
    with pytest.raises(ValueError, match="Circular YAML from binding"):
        load_yaml(first)


def test_legacy_uppercase_yaml_is_rejected(tmp_path):
    config = tmp_path / "legacy.yml"
    config.write_text(json.dumps({"TASK": "simulation"}), encoding="utf-8")

    with pytest.raises(ConfigError, match=r"\[root.TASK\] unknown field"):
        Orchestrator(Namespace(config=str(config)))


def test_seed_validation_rejects_bool(tmp_path):
    model_type = f"{SmokeModel.__module__}.SmokeModel"
    write_model(tmp_path / "model.yml", model_type)
    write_task(tmp_path / "scenario.yml", "simulation", {"demo": {"from": "model.yml"}})
    orchestrator = Orchestrator(Namespace(config=str(tmp_path / "scenario.yml")))

    with pytest.raises(TypeError, match="seed must be an integer"):
        Workflow(orchestrator, seed=True).run()


def test_from_npz_remains_a_data_reference(tmp_path):
    config = tmp_path / "data.yml"
    config.write_text('{"from": "observations.npz"}', encoding="utf-8")

    assert load_yaml(config) == {"from": "observations.npz"}


def test_loop_configuration_reaches_scheduler(tmp_path):
    source_type = f"{SourceModel.__module__}.SourceModel"
    target_type = f"{TargetModel.__module__}.TargetModel"
    write_model(tmp_path / "source.yml", source_type)
    write_model(tmp_path / "target.yml", target_type)
    config = tmp_path / "loop.yml"
    write_task(
        config,
        "simulation",
        {
            "source": {"from": "source.yml"},
            "target": {"from": "target.yml"},
        },
        links={
            "iterative": {
                "mode": "LOOP",
                "source": {"model": "source", "item": "u"},
                "target": {"model": "target", "item": "u"},
                "loop": {
                    "max_iterations": 12,
                    "tolerance": 1.0e-4,
                    "relaxation": 0.6,
                    "convergence_vars": ["u"],
                    "divergence_action": "continue",
                },
            }
        },
    )

    scheduler = SimulatorBuilder().build(Orchestrator(Namespace(config=str(config))))
    config = scheduler.links[0].config

    assert config.mode == CouplingKinds.LOOP
    assert config.max_iterations == 12
    assert config.tolerance == 1.0e-4
    assert config.relaxation == 0.6
    assert config.convergence_vars == ["u"]
    assert config.divergence_action == DivergenceAction.CONTINUE


def test_callback_ids_support_configuration_and_removal(tmp_path):
    model_type = f"{SmokeModel.__module__}.SmokeModel"
    write_model(tmp_path / "model.yml", model_type)
    callback_type = f"{CallbackStub.__module__}.CallbackStub"
    config = tmp_path / "callback.yml"
    write_task(
        config,
        "simulation",
        {"demo": {"from": "model.yml"}},
        run={
            "callbacks": [
                {"id": "logger", "class": callback_type, "params": {"prefix": "demo"}}
            ]
        },
    )

    scheduler = SimulatorBuilder().build(Orchestrator(Namespace(config=str(config))))

    assert scheduler._callbacks[0].id == "logger"
    scheduler.remove_callback("logger")
    assert scheduler._callbacks == []


def test_losses_use_standard_component_registry():
    assert resolve_component("mse", "loss") is TrajectoryMSELoss
