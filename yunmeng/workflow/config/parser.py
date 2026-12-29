# -*- encoding: utf-8 -*-
"""
Copyright (C) 2025, The YunmengEnvs Project Contributors. Welcome aboard YunmengEnvs!

Versioned YAML loading, strict structural checks, and reference validation.
"""

import argparse
import copy
from pathlib import Path
from collections import defaultdict

from yunmeng.setting import logger, settings
from yunmeng.workflow.config.loader import load_yaml

SCHEMA_VERSION = "0.1"


# region Helper functions
class ConfigError(ValueError):
    """Configuration error annotated with a YAML path."""

    def __init__(self, path: str, message: str):
        super().__init__(f"[{path}] {message}")
        self.path = path


def _mapping(value, path: str) -> dict:
    """Validate that the value is a mapping."""
    if not isinstance(value, dict):
        raise ConfigError(path, "must be a mapping.")
    return value


def _required(config: dict, names: tuple[str, ...], path: str):
    for name in names:
        if name not in config:
            raise ConfigError(f"{path}.{name}", "missing required field.")


def _unknown(config: dict, allowed: set[str], path: str):
    """Validate that the config has no unknown fields."""
    for key in config:
        if key not in allowed:
            raise ConfigError(f"{path}.{key}", "unknown field.")


# region Configure parser
class Orchestrator:
    """Load and validate a task configuration."""

    def __init__(self, configs: argparse.Namespace):
        self._config_file = configs.config
        self._root = Path(self._config_file).resolve().parent
        self._configs: dict = defaultdict()
        self._load()

    @property
    def configs(self) -> dict:
        """Return the configuration content."""
        return copy.deepcopy(self._configs)

    @property
    def experiment_id(self) -> str:
        """Return the experiment group id."""
        return self._configs["experiment"]

    @property
    def task_type(self) -> str:
        """Return task type."""
        return self._configs["task"]

    @property
    def runtimes(self) -> dict:
        """Return common execution options."""
        return self._configs["run"]

    @property
    def models(self) -> dict:
        """Return model configurations."""
        return self._configs["models"]

    @property
    def links(self) -> dict:
        """Return coupling link configs."""
        return self._configs["links"]

    @property
    def estimation(self) -> dict:
        """Return the estimation task configuration."""
        return self._configs.get("estimation")

    def summary(self) -> str:
        """Return a concise description of the task."""
        model_ids = list(self.models)
        link_ids = list(self.links)
        return (
            f"Task: {self.task_type}, Models: {len(model_ids)} ({model_ids}), "
            f"Links: {len(link_ids)} ({link_ids})"
        )

    def _load(self):
        """Load and validate the configuration."""
        path = Path(self._config_file)
        if not path.exists():
            raise ConfigError(str(path), "config file does not exist.")
        raw = _mapping(load_yaml(path), str(path))
        _unknown(
            raw,
            {
                "schema_version",
                "experiment",
                "task",
                "run",
                "estimation",
                "models",
                "links",
            },
            "root",
        )
        _required(raw, ("schema_version", "task", "models"), "root")
        if str(raw["schema_version"]) != SCHEMA_VERSION:
            raise ConfigError(
                "schema_version",
                f"expected '{SCHEMA_VERSION}', got {raw['schema_version']!r}.",
            )

        experiment = raw.get("experiment", "yunmeng")
        if not isinstance(experiment, str) or not experiment.strip():
            raise ConfigError("experiment", "must be a non-empty string.")
        task = str(raw["task"]).lower()
        if task not in ("simulation", "estimation"):
            raise ConfigError("task", f"unknown task type {task!r}.")
        run = _mapping(raw.get("run") or {}, "run")
        self._check_run(run)
        estimation = raw.get("estimation")
        if task == "estimation":
            estimation = _mapping(estimation, "estimation")
            self._check_estimation(estimation)
        elif estimation is not None:
            raise ConfigError("estimation", "is only valid when task is estimation.")

        self._configs = {
            "schema_version": SCHEMA_VERSION,
            "experiment": experiment.strip(),
            "task": task,
            "run": copy.deepcopy(run),
            "estimation": copy.deepcopy(estimation),
            "models": self._parse_models(_mapping(raw["models"], "models")),
            "links": self._parse_links(raw.get("links") or {}),
        }
        self._check_references()
        settings.load(
            {
                "log_level": run.get("log_level", "INFO"),
                "device": run.get("device", "cpu"),
            }
        )
        logger.info(f"Yunmeng configs loaded. {self.summary()}.")

    def _check_run(self, run: dict):
        """Validate the runtime configuration."""
        _unknown(
            run,
            {
                "seed",
                "device",
                "log_level",
                "timeout",
                "max_steps",
                "log_freq",
                "callbacks",
            },
            "run",
        )
        for name in ("timeout", "max_steps", "log_freq"):
            if name in run and float(run[name]) < 0:
                raise ConfigError(f"run.{name}", "must be >= 0.")
        if "seed" in run and (
            isinstance(run["seed"], bool) or not isinstance(run["seed"], int)
        ):
            raise ConfigError("run.seed", "must be an integer.")
        callbacks = run.get("callbacks") or []
        if not isinstance(callbacks, list):
            raise ConfigError("run.callbacks", "must be a list.")
        for index, callback in enumerate(callbacks):
            path = f"run.callbacks.{index}"
            callback = _mapping(callback, path)
            _unknown(callback, {"id", "class", "params"}, path)
            _required(callback, ("id", "class"), path)

    def _check_estimation(self, estimation: dict):
        """Validate the conditional estimation chapter."""
        _unknown(
            estimation,
            {"target", "parameters", "estimator", "loss", "data"},
            "estimation",
        )
        _required(estimation, ("target", "estimator", "loss", "data"), "estimation")
        for name in ("estimator", "loss"):
            component = _mapping(estimation[name], f"estimation.{name}")
            _unknown(component, {"type", "params"}, f"estimation.{name}")
            _required(component, ("type",), f"estimation.{name}")
        _mapping(estimation["data"], "estimation.data")
        parameters = estimation.get("parameters") or []
        if not isinstance(parameters, list) or not all(
            isinstance(name, str) for name in parameters
        ):
            raise ConfigError("estimation.parameters", "must be a list of strings.")

    def _parse_models(self, configs: dict) -> dict:
        """Parse the model configurations."""
        models = {}
        for model_id, entry in configs.items():
            path = f"models.{model_id}"
            entry = _mapping(entry, path)
            if "from" in entry:
                _unknown(entry, {"from", "inputs", "outputs"}, path)
                model = self._load_model(model_id, entry["from"])
            else:
                model = self._validate_model(model_id, entry)
            model["id"] = model_id
            ports = self._parse_ports(entry, path)
            model.update(**ports)
            models[model_id] = model
        return models

    def _load_model(self, model_id: str, relative_path: str) -> dict:
        """Load and validate the model configuration."""
        source = Path(relative_path)
        path = source if source.is_absolute() else self._root / source
        if not path.exists():
            raise ConfigError(
                f"models.{model_id}.from", f"file {relative_path!r} does not exist."
            )
        model = _mapping(load_yaml(path), f"models.{model_id}")
        return self._validate_model(model_id, model)

    def _validate_model(self, model_id: str, model: dict) -> dict:
        """Validate a loaded or inline-expanded model configuration."""
        _unknown(
            model,
            {
                "schema_version",
                "type",
                "description",
                "time",
                "space",
                "data",
                "solver",
                "operators",
                "custom",
            },
            f"models.{model_id}",
        )
        _required(
            model,
            ("schema_version", "type", "time", "space"),
            f"models.{model_id}",
        )
        if str(model["schema_version"]) != SCHEMA_VERSION:
            raise ConfigError(f"models.{model_id}.schema_version", "expected '0.1'.")
        self._check_time(model_id, _mapping(model["time"], f"models.{model_id}.time"))
        self._check_space(
            model_id, _mapping(model["space"], f"models.{model_id}.space")
        )
        if model.get("solver"):
            self._check_solver(model_id, model["solver"])
        for index, operator in enumerate(model.get("operators") or []):
            if "type" not in operator:
                raise ConfigError(
                    f"models.{model_id}.operators.{index}", "missing type."
                )
        return copy.deepcopy(model)

    @staticmethod
    def _check_time(model_id: str, config: dict):
        path = f"models.{model_id}.time"
        _unknown(config, {"start", "end", "step"}, path)
        _required(config, ("start", "end", "step"), path)
        if float(config["step"]) <= 0:
            raise ConfigError(f"{path}.step", "must be > 0.")

    @staticmethod
    def _check_space(model_id: str, config: dict):
        path = f"models.{model_id}.space"
        _unknown(config, {"type", "params", "load_from", "patches", "zones"}, path)
        _required(config, ("type",), path)
        if not config.get("load_from") and "params" not in config:
            raise ConfigError(path, "missing params or load_from.")

    @staticmethod
    def _check_solver(model_id: str, config: dict):
        path = f"models.{model_id}.solver"
        config = _mapping(config, path)
        _unknown(
            config,
            {"id", "type", "params", "ics", "bcs", "coupled_bcs", "expose"},
            path,
        )
        _required(config, ("id", "type"), path)
        for kind in ("ics", "bcs", "coupled_bcs"):
            for index, condition in enumerate(config.get(kind) or []):
                required = {"id", "field"}
                if kind != "coupled_bcs":
                    required.add("type")
                missing = required - condition.keys()
                if missing:
                    raise ConfigError(
                        f"{path}.{kind}.{index}", f"missing {sorted(missing)}."
                    )

    @staticmethod
    def _parse_ports(entry: dict, model_path: str) -> dict:
        ports = {}
        for direction in ("inputs", "outputs"):
            values = entry.get(direction) or []
            if not isinstance(values, list):
                raise ConfigError(f"{model_path}.{direction}", "must be a list.")
            for index, port in enumerate(values):
                _required(port, ("id",), f"{model_path}.{direction}.{index}")
            ports[direction] = copy.deepcopy(values)
        return ports

    def _parse_links(self, configs) -> dict:
        """Parse and validate the links configuration."""
        configs = _mapping(configs, "links")
        links = {}
        for link_id, link in configs.items():
            path = f"links.{link_id}"
            link = _mapping(link, path)
            _unknown(
                link,
                {"source", "target", "mode", "loop", "adapters", "if_use"},
                path,
            )
            _required(link, ("source", "target"), path)
            for endpoint in ("source", "target"):
                value = _mapping(link[endpoint], f"{path}.{endpoint}")
                _required(value, ("model", "item"), f"{path}.{endpoint}")
            links[link_id] = copy.deepcopy(link)
        return links

    def _check_references(self):
        if self.task_type == "estimation":
            if self.links:
                raise ConfigError("links", "estimation tasks cannot define links.")
            estimation = self._configs["estimation"]
            if estimation["target"] not in self.models:
                raise ConfigError("estimation.target", "references an unknown model.")
            generated_by = estimation["data"].get("generated_by")
            if generated_by and generated_by not in self.models:
                raise ConfigError("estimation.data.generated_by", "unknown model.")
        for link_id, link in self.links.items():
            for endpoint in ("source", "target"):
                model_id = link[endpoint]["model"]
                if model_id not in self.models:
                    raise ConfigError(
                        f"links.{link_id}.{endpoint}.model", "unknown model."
                    )
