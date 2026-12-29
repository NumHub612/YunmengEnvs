# -*- encoding: utf-8 -*-
"""
Copyright (C) 2026, The YunmengEnvs Project Contributors. Welcome aboard YunmengEnvs!

Simulation graph assembly.
"""

from yunmeng.numerics.algos import available, get_class
from yunmeng.setting import logger
from yunmeng.standard.solution import (
    CouplingConfig,
    CouplingKinds,
    ILinkableModel,
    IModelCallback,
)
from yunmeng.workflow.assembly.model import ModelAssembly, resolve_dotted
from yunmeng.workflow.config.parser import Orchestrator
from yunmeng.workflow.runtime.scheduler import Scheduler


class SimulatorBuilder:
    """Create a Scheduler with models, coupling links, and callbacks."""

    def __init__(self):
        self._assembly = ModelAssembly()

    @property
    def model_instances(self) -> dict:
        """Return models created by the latest build."""
        return self._assembly.model_instances

    def build(self, orchestrator: Orchestrator) -> Scheduler:
        """Build an assembled scheduler."""
        self._assembly = ModelAssembly(orchestrator.models)
        scheduler = Scheduler()
        # assembly models
        for model_id, config in self._assembly.configs.items():
            model = self._assembly.build_model(model_id, config)
            scheduler.add(model)  # model un-initialized
            logger.info(f"Model '{model_id}' (TYPE={config.get('type')}) built.")

        # build links
        self._build_links(orchestrator.links, scheduler)

        # build callbacks
        scheduler.runtimes = dict(orchestrator.runtimes or {})
        for callback in scheduler.runtimes.get("callbacks") or []:
            scheduler.add_callback(self._build_callback(callback))
        return scheduler

    def _build_links(self, link_configs: dict, scheduler: Scheduler):
        """Build links between models in scheduler."""
        for link_id, link in (link_configs or {}).items():
            if link.get("if_use", True) is False:
                logger.info(f"Link '{link_id}' disabled, skipped.")
                continue

            source_model = self._model_of(link_id, link["source"])
            target_model = self._model_of(link_id, link["target"])
            source_port = self._port_of(
                link_id, source_model, link["source"]["item"], True
            )
            target_port = self._port_of(
                link_id, target_model, link["target"]["item"], False
            )
            source_elements, target_elements = self._element_mapping(link)
            adapters = self._build_adapter_chain(link_id, link)
            scheduler.link(
                source_port,
                target_port,
                config=self._coupling_config(link),
                source_elements=source_elements,
                target_elements=target_elements,
                adapter_chain=adapters,
            )

    def _model_of(self, link_id: str, endpoint: dict):
        """Return a model from a link endpoint."""
        model_id = endpoint["model"]
        model = self._assembly.get(model_id)
        if model is None:
            raise ValueError(f"Link '{link_id}' model '{model_id}' not built.")
        return model

    @staticmethod
    def _port_of(link_id: str, model: ILinkableModel, item: str, is_output: bool):
        """Return a port from a link endpoint."""
        full_id = f"{model.id}.{item}"
        port = model.get_output(full_id) if is_output else model.get_input(full_id)
        if port is None:
            kind = "output" if is_output else "input"
            raise ValueError(
                f"Link {link_id}: model {model.id} has no {kind} port {full_id}."
            )
        return port

    @staticmethod
    def _coupling_config(link: dict) -> CouplingConfig:
        """Return a coupling config from a link."""
        mode = str(link.get("mode", "PULL")).strip().upper()
        if mode == "LOOP":
            params = dict(link.get("loop", {}))
            if "divergence_action" in params:
                from yunmeng.standard.solution import DivergenceAction

                params["divergence_action"] = DivergenceAction[
                    str(params["divergence_action"]).upper()
                ]
            return CouplingConfig(mode=CouplingKinds.LOOP, **params)
        return CouplingConfig(mode=CouplingKinds.PULL)

    def _element_mapping(self, link: dict) -> tuple:
        """Map elements between source and target ports."""
        source = self._io_item_ids(
            link["source"]["model"], link["source"]["item"], "outputs"
        )
        target = self._io_item_ids(
            link["target"]["model"], link["target"]["item"], "inputs"
        )
        return source, target

    def _io_item_ids(self, model_id: str, item: str, direction: str) -> list:
        ports = (self._assembly.configs.get(model_id)).get(direction) or []
        for port in ports:
            if port.get("id") == item:
                return (port.get("position") or {}).get("ids")
        return None

    @staticmethod
    def _build_adapter_chain(link_id: str, link: dict) -> list:
        adapters = []
        for index, adapter in enumerate(link.get("adapters") or []):
            adapter_type = adapter["type"]
            cls = get_class(adapter_type)
            if cls is None and "." in str(adapter_type):
                cls = resolve_dotted(adapter_type)
            if cls is None:
                raise ValueError(
                    f"Link '{link_id}': unknown adapter '{adapter_type}' "
                    f"(registered: {available('adapter')})."
                )
            aId = f"{link_id}.adapter{index}"
            aArgs = dict(adapter.get("params") or {})
            adapters.append(cls(aId, **aArgs))
        return adapters or None

    @staticmethod
    def _build_callback(config: dict) -> IModelCallback:
        cls = resolve_dotted(config["class"])
        return cls(config["id"], **(config.get("params") or {}))
