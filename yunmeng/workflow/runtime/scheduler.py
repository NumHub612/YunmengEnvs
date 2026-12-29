# -*- encoding: utf-8 -*-
"""
Copyright (C) 2026, The YunmengEnvs Contributors. Welcome aboard YunmengEnvs!

Scheduler: drives a coupling graph of linkable models step by step.
"""

import time
from dataclasses import dataclass, field

from yunmeng.standard.capabilities import IScheduler, ISnapshottable
from yunmeng.standard.solution import (
    CouplingConfig,
    CouplingKinds,
    ILinkableModel,
    IModelCallback,
    IExchangeItem,
    ModelEvent,
    ModelStatus,
)
from yunmeng.numerics.algos import ym_register
from yunmeng.setting import logger
from yunmeng.solutions.commons.links import (
    ElementMapAdapter,
    FixedPointCoupler,
    PullCoupler,
)
from yunmeng.solutions.commons.models import BaseAdapter, BaseInput, BaseOutput


# region Link
@dataclass
class Link:
    """One coupling link between an output port and an input port."""

    source_port: IExchangeItem
    target_port: IExchangeItem
    config: CouplingConfig = field(default_factory=CouplingConfig)

    @property
    def source_model(self) -> ILinkableModel:
        return self.source_port.owner

    @property
    def target_model(self) -> ILinkableModel:
        return self.target_port.owner


# region ExecutionPlan
class ExecutionPlan:
    """Topological order over PULL links + LOOP component clusters."""

    def __init__(self):
        self.order: list[ILinkableModel] = []
        self.clusters: dict = (
            {}
        )  # model identity -> list of (cluster_key, members, config)

    @classmethod
    def build(cls, models: list[ILinkableModel], links: list[Link]) -> "ExecutionPlan":
        """Builds a plan from a list of models and links."""
        plan = cls()
        pull_links = [l for l in links if l.config.mode != CouplingKinds.LOOP]
        loop_links = [l for l in links if l.config.mode == CouplingKinds.LOOP]

        # PULL topological order: Kahn's algorithm
        model_by_id = {m.id: m for m in models}
        indeg = {mid: 0 for mid in model_by_id}  #  in-degree
        ids = [m.id for m in models]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Model IDs must be unique: [{ids}].")

        downstream = {}
        for l in pull_links:
            s, t = l.source_model, l.target_model
            if s is None or t is None or s is t:
                continue
            downstream.setdefault(s.id, []).append(t.id)
            indeg[t.id] += 1

        ready = [mid for mid, d in indeg.items() if d == 0]
        order = []
        while ready:
            mid = ready.pop()
            order.append(model_by_id[mid])
            for nid in downstream.get(mid, []):
                indeg[nid] -= 1
                if indeg[nid] == 0:  # no more dependencies
                    ready.append(nid)
        if len(order) != len(models):
            cyclic = [m.id for mid, m in model_by_id.items() if indeg[mid] > 0]
            raise ValueError(
                "PULL dependency graph contains a cycle involving "
                f"{cyclic}; feedback links must be declared with mode LOOP."
            )
        plan.order = order

        # LOOP clusters: connected components over loop links
        parent = {m.id: m.id for m in models}

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for l in loop_links:
            s, t = l.source_model, l.target_model
            if s is None or t is None:
                continue
            parent[find(s.id)] = find(t.id)

        cluster_cfg = {}
        for l in loop_links:
            s = l.source_model
            if s is None:
                continue
            cluster_cfg.setdefault(find(s.id), l.config)

        members = {}
        for m in models:
            members.setdefault(find(m.id), []).append(m)
        for root, ms in members.items():
            if root not in cluster_cfg or len(ms) < 2:
                continue
            for m in ms:
                plan.clusters.setdefault(m.id, []).append(
                    (root, tuple(ms), cluster_cfg[root])
                )
        return plan


# region Scheduler
@ym_register("scheduler")
class Scheduler(IScheduler):
    """Step-wise driver for a mixed PULL / LOOP coupling graph."""

    @classmethod
    def get_name(cls) -> str:
        return "Scheduler"

    def __init__(self, loop_coupler: FixedPointCoupler = None):
        """Create an empty scheduler.

        NOTE: if no loop_coupler is provided, the scheduler will
        use a default FixedPointCoupler with a default tolerance.
        """
        self._models: list[ILinkableModel] = []
        self._links: list[Link] = []
        self._loop_coupler = loop_coupler or FixedPointCoupler()
        self._pull_strategy = PullCoupler()
        self._plan = ExecutionPlan()
        self.results: list = []
        self.runtimes: dict = {}
        self._callbacks: list = []
        self._step_count = 0
        self._started_at: float = None

    # -- graph construction -------------------------

    def add(self, model: ILinkableModel):
        """Add a model to the scheduler.
        Rejecting a different instance with the same ID.
        """
        for m in self._models:
            if m is model:
                return
            if m.id == model.id:
                raise ValueError(f"Duplicated model id: {model.id!r}.")
        self._models.append(model)

    def link(
        self,
        source_port: BaseOutput,
        target_port: BaseInput,
        config: CouplingConfig = None,
        source_elements: list = None,
        target_elements: list = None,
        adapter_chain: list = None,
    ):
        """Connect two ports (PULL by default)."""
        config = config or CouplingConfig()
        adapted = adapter_chain is not None or source_elements is not None
        self._check_compatible(source_port, target_port, adapted=adapted)

        provider = source_port
        if adapter_chain:
            for adapter in adapter_chain:
                provider.add_adapter(adapter)
                provider = adapter
        if source_elements is not None:
            adapter = ElementMapAdapter(
                f"element_map.{source_port.id}.{target_port.id}"
            )
            adapter.set_mapping(target_port, provider, source_elements, target_elements)
            provider = adapter
        elif target_port.is_connected:
            raise ValueError(
                f"Input port '{target_port.id}' already has a provider; "
                f"an input accepts exactly one provider "
                f"(use an adapter chain for fan-in reduction)."
            )
        provider.add_consumer(target_port)

        for model in (source_port.owner, target_port.owner):
            if model is not None:
                self.add(model)
            else:
                raise ValueError(
                    f"Cannot link ports {source_port.id} and {target_port.id}: "
                    f"one of the models is not registered."
                )
        self._links.append(Link(source_port, target_port, config))

    @staticmethod
    def _check_compatible(
        source_port: BaseOutput, target_port: BaseInput, adapted: bool
    ):
        """Check that the ports are compatible."""
        sq, tq = source_port.quantity, target_port.quantity
        if not adapted and sq.name != tq.name:
            raise ValueError(
                f"Quantity mismatch: '{source_port.id}' provides "
                f"'{sq.name}' but '{target_port.id}' expects '{tq.name}'. "
                f"Insert an adapter (e.g. ScaleOutput) to convert."
            )
        if sq.unit and tq.unit and sq.unit != tq.unit:
            logger.warning(
                f"Unit mismatch on link {source_port.id} -> {target_port.id}: "
                f"'{sq.unit}' vs '{tq.unit}'; make sure an adapter converts."
            )
        s_step = getattr(source_port.time_span, "step", None)
        t_step = getattr(target_port.time_span, "step", None)
        if s_step and t_step and s_step != t_step:
            logger.warning(
                f"Time-step mismatch on link {source_port.id} ({s_step}s) -> "
                f"{target_port.id} ({t_step}s); values are pulled as-is."
            )

    def unlink(self, source_port: BaseOutput, target_port: BaseInput) -> bool:
        """Remove a link between two ports."""
        for i, l in enumerate(self._links):
            if l.source_port is source_port and l.target_port is target_port:
                del self._links[i]
                if target_port.provider is source_port:
                    source_port.remove_consumer(target_port)
                return True
        return False

    def rebuild(self):
        """Rebuild the execution plan."""
        self._plan = ExecutionPlan.build(self._models, self._links)

    @property
    def models(self) -> list:
        return self._models

    @property
    def links(self) -> list:
        return list(self._links)

    @property
    def execution_order(self) -> list:
        return [m.id for m in self._plan.order]

    # -- lifecycle ----------------------------------

    def initialize(self):
        errors = []
        for m in self._models:
            errors += m.validate()
        if errors:
            raise ValueError("Validation failed:\n  " + "\n  ".join(errors))
        for m in self._models:
            m.initialize()
        self.rebuild()
        self._step_count = 0

    def finish(self):
        for m in self._models:
            if m.status not in (ModelStatus.CREATED,):
                try:
                    m.finish()
                except Exception as e:
                    logger.warning(f"finish() of '{m.id}' failed: {e}")

    # -- stepping -----------------------------------

    def step(self) -> list:
        results = []
        done_clusters = set()
        self._fire(ModelEvent.STEP_BEGIN, step=self._step_count)
        for m in self._plan.order:
            if m.status in (ModelStatus.DONE, ModelStatus.FAILED):
                continue
            entries = self._plan.clusters.get(m.id, None)

            # if no loops, just update the model
            if not entries:
                m.update()
                continue

            # iterate the loop clusters
            for key, members, cfg in entries:
                if key in done_clusters:
                    continue
                done_clusters.add(key)
                if len(members) == 2:  # 2-member loop
                    results.append(
                        self._loop_coupler.iterate(members[0], members[1], cfg)
                    )
                else:  # multi-member loop
                    results.append(self._iterate_cluster(members, cfg))
        self.results.extend(results)
        self._step_count += 1
        self._fire(ModelEvent.STEP_END, step=self._step_count, results=results)
        return results

    def _iterate_cluster(self, members: tuple, cfg: CouplingConfig):
        """Pairwise fixed-point sweep for >2-member LOOP clusters."""
        last = None
        for k in range(cfg.max_iterations):
            residuals = []
            for a, b in zip(members, members[1:] + members[:1]):
                last = self._loop_coupler.iterate(a, b, cfg)
                residuals.append(last.residual)
            if last is not None and last.converged:
                return last
        return last

    # -- graph-level state --------------------------

    def snapshot_graph(self) -> dict:
        """Return a snapshot of the current graph state."""
        return {
            m.id: m.snapshot() for m in self._models if isinstance(m, ISnapshottable)
        }

    def restore_graph(self, snapshot: dict):
        """Restore the graph state from a snapshot."""
        for m in self._models:
            if isinstance(m, ISnapshottable) and m.id in snapshot:
                m.restore(snapshot[m.id])

    # -- callbacks ----------------------------------

    def add_callback(self, callback: IModelCallback):
        if callback not in self._callbacks:
            self._callbacks.append(callback)

    def remove_callback(self, callback: IModelCallback):
        if callback in self._callbacks:
            self._callbacks.remove(callback)

    def _fire(self, event: str, **context):
        for cb in list(self._callbacks):
            cb.on_event(event, self, context)

    # -- run ----------------------------------------

    def run(self, max_steps: int = None, timeout: float = None) -> list:
        """Run until all models finish, fail, or the step/timeout limit is reached.

        Args:
            max_steps: Optional maximum scheduler steps; None uses model completion.
            timeout: Optional wall-clock timeout overriding ``settings['timeout']``.

        Returns:
            A list of coupling results collected during execution. Model cleanup is
            attempted in a ``finally`` block before this method returns or raises.
        """
        timeout = self.runtimes.get("timeout") if timeout is None else timeout
        log_freq = int(self.runtimes.get("log_freq", 0) or 0)
        all_results = []
        n = 0
        self._started_at = time.monotonic()
        try:
            while True:
                active = [
                    m
                    for m in self._models
                    if m.status not in (ModelStatus.DONE, ModelStatus.FAILED)
                ]
                if not active:
                    break
                if max_steps is not None and n >= max_steps:
                    break
                if timeout and time.monotonic() - self._started_at > float(timeout):
                    raise TimeoutError(f"Scheduler run exceeded timeout={timeout}s.")

                # run one step
                all_results.extend(self.step())
                n += 1

                if log_freq and n % log_freq == 0:
                    logger.info(
                        f"step {n}: "
                        + ", ".join(f"{m.id}={m.status.value}" for m in self._models)
                    )
            failed = [m for m in self._models if m.status == ModelStatus.FAILED]
            for m in failed:
                logger.error(f"model '{m.id}' FAILED: {m.get_last_error()}")
            return all_results
        finally:
            self.finish()

    def attach(self, composition):
        """Bind a composition: adopt its models and wire its links."""
        pass

    #     for m in composition.models.values():
    #         self.add(m)
    #     for link in composition.links.values():
    #         src = self._instances_port(link.source)  # 按 PortRef 解析端口
    #         tgt = self._instances_port(link.target)
    #         self.link(src, tgt, config=link.config)

    @property
    def current_time(self) -> float:
        """Global clock: min over model current times (models own their clocks)."""
        times = [
            getattr(getattr(m, "status", None), "current_time", None)
            for m in self._models
        ]
        times = [t for t in times if t is not None]
        return min(times) if times else 0.0
