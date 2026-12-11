"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import pytest
import torch
from ase.build import bulk

from fairchem.core.common import nvtx as nvtx_mod
from fairchem.core.common.nvtx import (
    nvtx_backward_phase,
    nvtx_range_with_backward,
    override_nvtx_hooks,
    record_cuda_nvtx_range,
)
from fairchem.core.datasets.atomic_data import AtomicData, atomicdata_list_to_batch
from fairchem.core.models.uma.escn_md import (
    Linear_Force_Head,
    MLP_EFS_Head,
    MLP_Energy_Head,
)
from fairchem.core.models.uma.escn_moe import eSCNMDMoeBackbone


def _make_batch() -> AtomicData:
    atoms_list = []
    for idx in range(2):
        atoms = bulk("Cu", "fcc", a=3.6 + 0.05 * idx, cubic=True)
        atoms.rattle(0.05, seed=42 + idx)
        ad = AtomicData.from_ase(atoms, task_name="omat")
        ad.dataset = "omat"
        atoms_list.append(ad)
    return atomicdata_list_to_batch(atoms_list)


def _make_backbone(
    *,
    direct_forces: bool = False,
    regress_stress: bool = True,
    activation_checkpointing: bool = False,
    edge_chunk_size: int | None = None,
    use_quaternion_wigner: bool = True,
    cs_emb_grad: bool = True,
    num_layers: int = 2,
) -> eSCNMDMoeBackbone:
    kwargs: dict = {
        "max_num_elements": 100,
        "sphere_channels": 16,
        "lmax": 2,
        "mmax": 2,
        "otf_graph": True,
        "max_neighbors": 12,
        "use_pbc": True,
        "use_pbc_single": True,
        "cutoff": 4.0,
        "edge_channels": 16,
        "distance_function": "gaussian",
        "num_distance_basis": 8,
        "regress_forces": True,
        "regress_stress": regress_stress,
        "direct_forces": direct_forces,
        "num_layers": num_layers,
        "hidden_channels": 16,
        "norm_type": "rms_norm_sh",
        "act_type": "gate",
        "ff_type": "spectral",
        "chg_spin_emb_type": "rand_emb",
        "cs_emb_grad": cs_emb_grad,
        "dataset_list": ["oc20", "omol", "omat"],
        "num_experts": 4,
        "moe_layer_type": "pytorch",
        "use_composition_embedding": True,
        "activation_checkpointing": activation_checkpointing,
        "use_quaternion_wigner": use_quaternion_wigner,
    }
    if edge_chunk_size is not None:
        kwargs["edge_chunk_size"] = edge_chunk_size
    return eSCNMDMoeBackbone(**kwargs)


class _StrictLIFOTracker:
    """
    Records NVTX push/pop events and verifies strict LIFO matching.
    """

    def __init__(self) -> None:
        self.events: list[tuple[str, str, int]] = []
        self.stack: list[str] = []
        self.mismatches: list[tuple[int, str, str]] = []

    def push(self, name: str) -> None:
        self.events.append(("PUSH", name, len(self.stack)))
        self.stack.append(name)

    def pop(self, expected: str | None = None) -> None:
        top = self.stack.pop() if self.stack else "<EMPTY>"
        if expected is not None and top != expected:
            self.mismatches.append((len(self.events), expected, top))
        self.events.append(("POP", top, len(self.stack)))

    @property
    def pushed_names(self) -> list[str]:
        return [name for kind, name, _ in self.events if kind == "PUSH"]


def _run_with_strict_lifo(
    monkeypatch: pytest.MonkeyPatch,
    fn,
    *,
    backward_enabled: bool = True,
) -> _StrictLIFOTracker:
    tracker = _StrictLIFOTracker()
    orig_pop = nvtx_mod._nvtx_pop

    def _checked_pop(token: int | None = None) -> None:
        orig_pop(token)

    @staticmethod
    def _pb_fwd(ctx, state, *args):
        ctx.state = state
        if state.bwd1_tokens:
            expected = f"{state.name}: {nvtx_mod.get_nvtx_backward_phase()}"
            tok = state.bwd1_tokens.pop()
            if tracker.stack and tracker.stack[-1] != expected:
                tracker.mismatches.append(
                    (len(tracker.events), expected, tracker.stack[-1])
                )
            _checked_pop(tok)
        return (
            None,
            *(a.view_as(a) if isinstance(a, torch.Tensor) else a for a in args),
        )

    @staticmethod
    def _popb_bwd(ctx, *grad_args):
        real_grads = grad_args[1:]
        if ctx.state.bwd2_tokens:
            expected = f"{ctx.state.name}: BackwardBackward"
            tok = ctx.state.bwd2_tokens.pop()
            if tracker.stack and tracker.stack[-1] != expected:
                tracker.mismatches.append(
                    (len(tracker.events), expected, tracker.stack[-1])
                )
            _checked_pop(tok)
        return (None, *real_grads)

    monkeypatch.setattr(nvtx_mod._NVTXPushBackward, "forward", _pb_fwd)
    monkeypatch.setattr(nvtx_mod._NVTXPopBackward, "backward", _popb_bwd)

    with override_nvtx_hooks(
        tracker.push,
        tracker.pop,
        enabled=True,
        backward_enabled=backward_enabled,
    ):
        fn()
    return tracker


def test_conservative_training_all_nvtx_phases_and_lifo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify Forward, ForceBackward, BackwardBackward, and WeightBackward NVTX
    ranges are emitted with strict LIFO nesting and zero extra backward ops.
    """
    torch.manual_seed(42)
    batch = _make_batch()
    backbone = _make_backbone(direct_forces=False, regress_stress=True, num_layers=4)
    head = MLP_EFS_Head(backbone, wrap_property=False)
    backbone.train()
    head.train()

    def _step() -> None:
        for _ in range(2):
            b = batch.clone()
            backbone.zero_grad()
            head.zero_grad()
            with record_cuda_nvtx_range("forward"):
                emb = backbone(b)
                out = head(b, emb)
            loss = (
                out["energy"].sum() ** 2
                + (out["forces"] ** 2).sum()
                + (out["stress"] ** 2).sum()
            )
            with (
                record_cuda_nvtx_range("gradient-backward"),
                nvtx_backward_phase("WeightBackward"),
            ):
                loss.backward()

    tracker = _run_with_strict_lifo(monkeypatch, _step)
    assert tracker.stack == []
    assert tracker.mismatches == []

    names = set(tracker.pushed_names)
    expected_force_bwd = {
        "compute_energy: ForceBackward",
        "ReduceNodeToSystemEnergy: ForceBackward",
        "message passing 3: ForceBackward",
        "message passing 2: ForceBackward",
        "message passing 1: ForceBackward",
        "message passing 0: ForceBackward",
        "atomwise: ForceBackward",
        "edgewise: ForceBackward",
        "SO2Conv: ForceBackward",
        "MOLE: ForceBackward",
        "MOLE::linear: ForceBackward",
        "layer_radial_emb: ForceBackward",
        "edge embedding: ForceBackward",
        "PrepareWignerInvEnvelope: ForceBackward",
        "GaussianSmearing: ForceBackward",
        "PrepareWigner: ForceBackward",
        "obtain rotmat wigner quaternion: ForceBackward",
        "GenerateGraphEdgeVectors: ForceBackward",
        "get_pbc_distances: ForceBackward",
    }
    expected_bwd2 = {
        "GenerateGraphEdgeVectors: BackwardBackward",
        "get_pbc_distances: BackwardBackward",
        "PrepareWigner: BackwardBackward",
        "obtain rotmat wigner quaternion: BackwardBackward",
        "edge embedding: BackwardBackward",
        "GaussianSmearing: BackwardBackward",
        "PrepareWignerInvEnvelope: BackwardBackward",
        "layer_radial_emb: BackwardBackward",
        "message passing 0: BackwardBackward",
        "message passing 1: BackwardBackward",
        "message passing 2: BackwardBackward",
        "message passing 3: BackwardBackward",
        "edgewise: BackwardBackward",
        "SO2Conv: BackwardBackward",
        "MOLE: BackwardBackward",
        "MOLE::linear: BackwardBackward",
        "atomwise: BackwardBackward",
    }
    expected_weight_bwd = {
        "AutogradForcesAndStress.postprocess: WeightBackward",
        "ReduceNodeToSystemStress: WeightBackward",
        "ReduceNodeToSystemEnergy: WeightBackward",
        "message passing 3: WeightBackward",
        "message passing 2: WeightBackward",
        "message passing 1: WeightBackward",
        "message passing 0: WeightBackward",
        "atomwise: WeightBackward",
        "edgewise: WeightBackward",
        "SO2Conv: WeightBackward",
        "MOLE: WeightBackward",
        "MOLE::linear: WeightBackward",
        "MOLE::expert_weight_blend: WeightBackward",
        "layer_radial_emb: WeightBackward",
        "edge embedding: WeightBackward",
        "atom embedding: WeightBackward",
        "PrepareWigner: WeightBackward",
        "GenerateGraphEdgeVectors: WeightBackward",
        "get_pbc_distances: WeightBackward",
    }

    assert expected_force_bwd.issubset(names)
    assert expected_bwd2.issubset(names)
    assert expected_weight_bwd.issubset(names)
    # compute_energy WeightBackward is suppressed under conservative create_graph
    # training so it cannot span across message passing BackwardBackward ranges.
    assert "compute_energy: WeightBackward" not in names
    # Verify all 4 message passing BackwardBackward ranges are siblings at the same depth
    mp_bwd2_depths = {
        depth
        for kind, name, depth in tracker.events
        if kind == "PUSH"
        and name.startswith("message passing ")
        and name.endswith(": BackwardBackward")
    }
    assert len(mp_bwd2_depths) == 1
    # Weight-only ops must NOT be pulled into ForceBackward
    assert "MOLE::expert_weight_blend: ForceBackward" not in names
    assert "atom embedding: ForceBackward" not in names


def test_conservative_training_numerical_and_op_count_equivalence() -> None:
    """
    Verify backward NVTX hooks preserve exact outputs, gradients, and backward
    GEMM/BMM counts.
    """
    torch.manual_seed(7)
    batch = _make_batch()
    backbone = _make_backbone(direct_forces=False, regress_stress=True, num_layers=2)
    head = MLP_EFS_Head(backbone, wrap_property=False)
    backbone.train()
    head.train()

    results = {}
    for bwd_en in (False, True):
        b = batch.clone()
        backbone.zero_grad()
        head.zero_grad()
        with override_nvtx_hooks(
            lambda _n: None,
            lambda: None,
            enabled=bwd_en,
            backward_enabled=bwd_en,
        ):
            emb = backbone(b)
            with torch.profiler.profile() as prof_fb:
                out = head(b, emb)
            loss = (
                out["energy"].sum() ** 2
                + (out["forces"] ** 2).sum()
                + (out["stress"] ** 2).sum()
            )
            with (
                torch.profiler.profile() as prof_wb,
                nvtx_backward_phase("WeightBackward"),
            ):
                loss.backward()
        grads = {
            name: param.grad.detach().clone()
            for name, param in list(backbone.named_parameters())
            + list(head.named_parameters())
            if param.grad is not None
        }
        fb_ops = {
            e.key: e.count
            for e in prof_fb.key_averages()
            if any(
                k in e.key
                for k in (
                    "aten::mm",
                    "aten::bmm",
                    "aten::addmm",
                    "AddmmBackward",
                    "BmmBackward",
                )
            )
        }
        wb_ops = {
            e.key: e.count
            for e in prof_wb.key_averages()
            if any(
                k in e.key
                for k in (
                    "aten::mm",
                    "aten::bmm",
                    "aten::addmm",
                    "AddmmBackward",
                    "BmmBackward",
                )
            )
        }
        results[bwd_en] = (
            out["energy"].detach().clone(),
            out["forces"].detach().clone(),
            out["stress"].detach().clone(),
            grads,
            fb_ops,
            wb_ops,
        )

    e_off, f_off, s_off, g_off, fb_off, wb_off = results[False]
    e_on, f_on, s_on, g_on, fb_on, wb_on = results[True]

    assert torch.allclose(e_off, e_on, atol=1e-6, rtol=1e-6)
    assert torch.allclose(f_off, f_on, atol=1e-6, rtol=1e-6)
    assert torch.allclose(s_off, s_on, atol=1e-6, rtol=1e-6)
    assert set(g_off.keys()) == set(g_on.keys())
    for name in g_off:
        assert torch.allclose(g_off[name], g_on[name], atol=1e-6, rtol=1e-6), name
    assert fb_off == fb_on
    assert wb_off == wb_on


def test_forces_only_loss_and_eval_and_direct_forces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify LIFO balance for force-only loss (no energy term), eval mode
    (create_graph=False), direct-forces training, Euler Wigner, and
    cs_emb_grad=False.
    """
    torch.manual_seed(11)
    batch = _make_batch()

    # 1. Conservative forces-only (regress_stress=False), force-only loss (no energy loss)
    backbone_f = _make_backbone(
        direct_forces=False,
        regress_stress=False,
        use_quaternion_wigner=False,
        cs_emb_grad=False,
        num_layers=2,
    )
    head_f = MLP_EFS_Head(backbone_f, wrap_property=False)
    backbone_f.train()
    head_f.train()

    def _run_force_only_loss() -> None:
        b = batch.clone()
        emb = backbone_f(b)
        out = head_f(b, emb)
        loss = (out["forces"] ** 2).sum()
        with nvtx_backward_phase("WeightBackward"):
            loss.backward()

    tracker = _run_with_strict_lifo(monkeypatch, _run_force_only_loss)
    assert tracker.stack == []
    assert tracker.mismatches == []
    names = set(tracker.pushed_names)
    assert "obtain rotmat wigner original: ForceBackward" in names
    assert "obtain rotmat wigner original: BackwardBackward" in names
    assert "AutogradForces.postprocess: WeightBackward" in names

    # 2. Eval mode (create_graph=False, no loss.backward)
    backbone_f.eval()
    head_f.eval()

    def _run_eval() -> None:
        b = batch.clone()
        emb = backbone_f(b)
        head_f(b, emb)

    tracker_eval = _run_with_strict_lifo(monkeypatch, _run_eval)
    assert tracker_eval.stack == []
    assert tracker_eval.mismatches == []
    assert "SO2Conv: ForceBackward" in tracker_eval.pushed_names
    assert not any(n.endswith(": BackwardBackward") for n in tracker_eval.pushed_names)

    # 3. Direct-forces training
    backbone_d = _make_backbone(direct_forces=True, regress_stress=False, num_layers=1)
    head_d = Linear_Force_Head(backbone_d)
    backbone_d.train()
    head_d.train()

    def _run_direct() -> None:
        b = batch.clone()
        emb = backbone_d(b)
        out = head_d(b, emb)
        with nvtx_backward_phase("WeightBackward"):
            (out["forces"] ** 2).sum().backward()

    tracker_direct = _run_with_strict_lifo(monkeypatch, _run_direct)
    assert tracker_direct.stack == []
    assert tracker_direct.mismatches == []
    assert "L1CoefficientsToForces: WeightBackward" in tracker_direct.pushed_names
    assert "SO2Conv: WeightBackward" in tracker_direct.pushed_names


def test_activation_checkpointing_lifo(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Verify backward NVTX hooks stay balanced under activation checkpointing.
    """
    torch.manual_seed(13)
    batch = _make_batch()
    backbone = _make_backbone(
        direct_forces=False,
        regress_stress=True,
        activation_checkpointing=True,
        edge_chunk_size=16,
        num_layers=1,
    )
    head = MLP_EFS_Head(backbone, wrap_property=False)
    backbone.train()
    head.train()

    def _run_ac() -> None:
        b = batch.clone()
        emb = backbone(b)
        out = head(b, emb)
        loss = (
            out["energy"].sum() ** 2
            + (out["forces"] ** 2).sum()
            + (out["stress"] ** 2).sum()
        )
        with nvtx_backward_phase("WeightBackward"):
            loss.backward()

    tracker = _run_with_strict_lifo(monkeypatch, _run_ac)
    assert tracker.stack == []
    assert tracker.mismatches == []
    names = set(tracker.pushed_names)
    assert "SO2Conv: ForceBackward" in names
    assert "SO2Conv: BackwardBackward" in names
    assert "SO2Conv: WeightBackward" in names


def test_nvtx_range_exception_safety_and_disable_flag() -> None:
    """
    Verify forward range is popped on exception and backward_enabled=False
    emits forward-only ranges.
    """
    stack: list[str] = []
    pushed: list[str] = []

    def _push(name: str) -> None:
        pushed.append(name)
        stack.append(name)

    def _pop() -> None:
        stack.pop()

    x = torch.randn(4, 3, requires_grad=True)
    with (
        override_nvtx_hooks(_push, _pop, enabled=True, backward_enabled=True),
        pytest.raises(RuntimeError, match="boom"),
        nvtx_range_with_backward("failing_block") as ctx,
    ):
        x = ctx.push(x)
        raise RuntimeError("boom")
    assert stack == []
    assert pushed == ["failing_block"]

    pushed.clear()
    with override_nvtx_hooks(_push, _pop, enabled=True, backward_enabled=False):
        x2 = torch.randn(4, 3, requires_grad=True)
        with nvtx_range_with_backward("fwd_only") as ctx:
            x2 = ctx.push(x2)
            y = (x2 * 2.0).sum()
            y = ctx.pop(y)
        y.backward()
    assert stack == []
    assert pushed == ["fwd_only"]


def test_shadow_stack_out_of_order_pop_and_backward_phases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify shadow-stack out-of-order pop prevents cascading LIFO shifts when
    parallel autograd branches interleave, and verify compute_energy still
    emits WeightBackward in non-conservative training.
    """
    events: list[tuple[str, str]] = []
    stack: list[str] = []

    def _push(name: str) -> None:
        events.append(("PUSH", name))
        stack.append(name)

    def _pop() -> None:
        top = stack.pop()
        events.append(("POP", top))

    with override_nvtx_hooks(_push, _pop, enabled=True, backward_enabled=True):
        tok_mp1 = nvtx_mod._nvtx_push("MP1")
        tok_mole = nvtx_mod._nvtx_push("MOLE")
        tok_interleaved = nvtx_mod._nvtx_push("parallel_branch")

        # MOLE closes while parallel_branch is still open on top of the stack
        nvtx_mod._nvtx_pop(tok_mole)
        assert stack == ["MP1", "parallel_branch"]

        # MP1 closes while parallel_branch is still open
        nvtx_mod._nvtx_pop(tok_mp1)
        assert stack == ["parallel_branch"]

        # Parallel branch finishes cleanly
        nvtx_mod._nvtx_pop(tok_interleaved)
        assert stack == []

        # Popping an unknown/cross-thread token is a safe no-op
        nvtx_mod._nvtx_pop(999999999)
        assert stack == []

    # Verify non-conservative MLP_Energy_Head still emits compute_energy: WeightBackward
    torch.manual_seed(19)
    batch = _make_batch()
    backbone = _make_backbone(direct_forces=True, regress_stress=False, num_layers=1)
    head = MLP_Energy_Head(backbone, wrap_property=False)
    backbone.train()
    head.train()

    def _run_energy_only() -> None:
        b = batch.clone()
        emb = backbone(b)
        out = head(b, emb)
        with nvtx_backward_phase("WeightBackward"):
            (out["energy"] ** 2).sum().backward()

    tracker = _run_with_strict_lifo(monkeypatch, _run_energy_only)
    assert tracker.stack == []
    assert tracker.mismatches == []
    assert "compute_energy: WeightBackward" in tracker.pushed_names
