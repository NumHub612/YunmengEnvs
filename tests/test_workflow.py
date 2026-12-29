# -*- encoding: utf-8 -*-
"""Three complete Workflow scenarios using shared truth and hybrid models."""

from argparse import Namespace
from pathlib import Path

import numpy as np

from yunmeng.workflow import Orchestrator, Workflow


from yunmeng.numerics.fields import get_backend
from yunmeng.numerics.grids import Grid1D
from yunmeng.solutions.commons.dataset import quantity_of
from yunmeng.solutions.commons.models import BaseModel
from yunmeng.solvers.FdmDiffusionSv import FdmDiffusionSolver, FdmDiffusionSolverConfig
from yunmeng.solvers.HybCorrectionSv import (
    HybCorrectorSolver,
    HybDiffusionSolverConfig,
)
from yunmeng.solvers.commons.boundaries import DirichletBC
from yunmeng.solvers.commons.inits import PrescribedIC
from yunmeng.standard.capabilities import IEstimable, ParamMeta
from yunmeng.standard.solution import ModelMeta
from yunmeng.standard.supports import Region
from yunmeng.standard.types import ElementType


def _grid():
    grid = Grid1D(0.0, 1.0, 8)
    grid.add_region(Region("left", ElementType.CELL, np.array([0])))
    grid.add_region(Region("right", ElementType.CELL, np.array([7])))
    return grid


def _attach_conditions(solver, grid):
    centers = grid.cell_centers()[0].reshape(-1)
    initial = np.exp(-((centers - 0.5) ** 2) / (2 * 0.1**2))
    solver.add_ic(PrescribedIC("ic-u", "u", initial))
    solver.add_bc(DirichletBC("bc-left", "u", grid.get_region("left"), 0.0))
    solver.add_bc(DirichletBC("bc-right", "u", grid.get_region("right"), 0.0))


class TruthModel(BaseModel):
    """FDM reference model used by simulation and observation generation."""

    @classmethod
    def get_meta(cls):
        return ModelMeta(description="FDM reference model")

    @classmethod
    def get_name(cls):
        return "TruthModel"

    def __init__(self, config):
        super().__init__(config["id"])
        self._grid = _grid()
        self.solver = FdmDiffusionSolver(
            "truth",
            self._grid,
            FdmDiffusionSolverConfig(dt=0.01, end_time=0.02, nu=0.02),
            get_backend("numpy"),
        )
        _attach_conditions(self.solver, self._grid)
        self._output = self.create_output(quantity_of("u"))

    def _do_initialize(self):
        self.solver.initialize()

    def reset(self):
        self.solver.reset()

    def run(self, n_steps):
        return self.solver.run(n_steps)

    def supports_gradients(self):
        return False

    def _do_update(self, inquirers=None):
        self.solver.step()
        self._output.set_values(self.solver.get_solution("u").values)
        self.mark_done()


class HybridModel(BaseModel, IEstimable):
    """Trainable hybrid model with one bounded physical calibration parameter."""

    @classmethod
    def get_meta(cls):
        return ModelMeta(description="Trainable hybrid model")

    @classmethod
    def get_name(cls):
        return "HybridModel"

    def __init__(self, config):
        super().__init__(config["id"])
        self._grid = _grid()
        self.solver = HybCorrectorSolver(
            "hybrid",
            self._grid,
            HybDiffusionSolverConfig(
                dt=0.01,
                end_time=0.02,
                nu=0.008,
                hidden=4,
                device="cpu",
            ),
            get_backend("torch", device="cpu"),
        )
        _attach_conditions(self.solver, self._grid)
        self._input = self.create_input(quantity_of("u"), required=False)
        self._nu = 1.0

    def _do_initialize(self):
        self.solver.initialize()

    def parameter_metas(self):
        return [ParamMeta("nu", bounds=(0.0, 1.0))]

    def get_parameters(self, names=None):
        return np.asarray([self._nu])

    def set_parameters(self, values, names=None):
        self._nu = float(np.asarray(values).reshape(-1)[0])

    def supports_gradients(self):
        return True

    def reset(self):
        self.solver.reset()

    def run(self, n_steps):
        return self.solver.run(n_steps) * self._nu

    def train(self):
        self.solver.train()

    def eval(self):
        self.solver.eval()

    def _do_update(self, inquirers=None):
        self._input.pull()
        self.solver.step()
        self.mark_done()


FIXTURES = Path(__file__).parent / "fixtures" / "workflow"


def run_scenario(name: str):
    return Workflow(Orchestrator(Namespace(config=str(FIXTURES / name)))).run()


def test_simulation_scenario():
    """Compute the simulation scenario through the truth/hyb PULL link."""
    assert run_scenario("scenario.yml") == []


def test_training_scenario():
    """Compute one real Torch hybrid-model training epoch."""
    result = run_scenario("trainning.yml")

    assert len(result.history) == 1
    assert np.isfinite(result.history[0]["loss"])
    assert result.parameters == {"nu": 1.0}


def test_calibration_scenario():
    """Compute bounded DDS calibration of the hybrid model."""
    result = run_scenario("calibratior.yml")

    assert result.converged
    assert set(result.parameters) == {"nu"}
    assert 0.0 <= result.parameters["nu"] <= 1.0
    assert result.metrics["best_objective"] <= result.history[0]["objective"]
