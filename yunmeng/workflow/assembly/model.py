# -*- encoding: utf-8 -*-
"""
Copyright (C) 2026, The YunmengEnvs Project Contributors. Welcome aboard YunmengEnvs!

Small shared model factory.
"""

import importlib

from yunmeng.numerics.algos import get_class, kind_of


def resolve_dotted(path: str) -> type:
    """Resolve a class from its fully qualified dotted path."""
    module_name, class_name = path.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, class_name)


def resolve_component(name: str, kind: str) -> type:
    """Resolve a registered component class."""
    cls = get_class(name)
    actual = kind_of(name)
    if actual != kind:
        raise ValueError(f"'{name}' is a {actual}, not a {kind}.")
    return cls


class ModelAssembly:
    """Create configured models."""

    def __init__(self, model_configs: dict = None):
        self._configs = dict(model_configs or {})
        self._instances = {}

    @property
    def configs(self) -> dict:
        """Return model configurations."""
        return self._configs

    @property
    def model_instances(self) -> dict:
        """Return a shallow copy of models."""
        return dict(self._instances)

    def build_model(self, model_id: str, config: dict):
        """Construct one model."""
        model_type = config.get("type")
        try:
            cls = resolve_component(model_type, "model")
        except KeyError:
            if "." not in str(model_type):
                raise
            cls = resolve_dotted(model_type)
        model = cls(config)
        self._instances[model_id] = model
        return model

    def build_all(self) -> dict:
        """Build all models."""
        for model_id, config in self._configs.items():
            self.build_model(model_id, config)
        return self.model_instances

    def get(self, model_id: str):
        """Return a built model."""
        return self._instances.get(model_id)
