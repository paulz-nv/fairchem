"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import itertools
import os
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
from torch.profiler import record_function

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

_NVTX_SYNC_ENABLED = os.getenv("FAIRCHEM_NVTX_SYNC", "0") == "1"
_NVTX_BACKWARD_ENABLED = os.getenv("FAIRCHEM_NVTX_BACKWARD", "1") != "0"

_CURRENT_BACKWARD_PHASE: str = "Backward"
_NVTX_FORCE_ENABLE: bool | None = None
_NVTX_FORCE_BACKWARD_ENABLE: bool | None = None
_NVTX_PUSH_FN: Callable[[str], Any] = torch.cuda.nvtx.range_push
_NVTX_POP_FN: Callable[[], Any] = torch.cuda.nvtx.range_pop
_NVTX_STACK_LOCAL = threading.local()
_NVTX_TOKEN_COUNTER = itertools.count(1)


def is_nvtx_enabled() -> bool:
    """
    Return whether NVTX range emission is currently enabled.
    """
    if _NVTX_FORCE_ENABLE is not None:
        return _NVTX_FORCE_ENABLE
    return torch.cuda.is_available()


def is_nvtx_backward_enabled() -> bool:
    """
    Return whether autograd-tracked backward NVTX ranges are currently enabled.
    """
    if not is_nvtx_enabled():
        return False
    if _NVTX_FORCE_BACKWARD_ENABLE is not None:
        return _NVTX_FORCE_BACKWARD_ENABLE
    return _NVTX_BACKWARD_ENABLED


def get_nvtx_backward_phase() -> str:
    """
    Return the active 1st-order backward NVTX phase label.
    """
    return _CURRENT_BACKWARD_PHASE


def _get_nvtx_stack() -> list[tuple[int, str]]:
    stack = getattr(_NVTX_STACK_LOCAL, "stack", None)
    if stack is None:
        stack = []
        _NVTX_STACK_LOCAL.stack = stack
    return stack


def _nvtx_push(name: str) -> int:
    token = next(_NVTX_TOKEN_COUNTER)
    _NVTX_PUSH_FN(name)
    _get_nvtx_stack().append((token, name))
    return token


def _nvtx_pop(token: int | None = None) -> None:
    stack = _get_nvtx_stack()
    if token is None:
        if stack:
            stack.pop()
        _NVTX_POP_FN()
        return

    if stack and stack[-1][0] == token:
        stack.pop()
        _NVTX_POP_FN()
        return

    # Out-of-order pop caused by interleaved parallel autograd branches:
    # temporarily unwind any displaced ranges above `token`, close `token`,
    # then re-push the displaced ranges in their original order so no
    # cascading LIFO shift occurs.
    for idx in range(len(stack) - 1, -1, -1):
        if stack[idx][0] == token:
            displaced = stack[idx + 1 :]
            del stack[idx:]
            for _ in range(len(displaced) + 1):
                _NVTX_POP_FN()
            for displaced_token, displaced_name in displaced:
                _NVTX_PUSH_FN(displaced_name)
                stack.append((displaced_token, displaced_name))
            return
    # Token not on this thread's stack (e.g. cross-thread autograd execution);
    # avoid popping an unrelated range.


@contextmanager
def override_nvtx_hooks(
    push_fn: Callable[[str], Any],
    pop_fn: Callable[[], Any],
    *,
    enabled: bool = True,
    backward_enabled: bool = True,
) -> Iterator[None]:
    """
    Temporarily override NVTX push/pop hooks (primarily for CPU unit tests).

    Args:
        push_fn: Callback invoked on NVTX range push with the range name.
        pop_fn: Callback invoked on NVTX range pop.
        enabled: Whether NVTX emission is forced enabled within this context.
        backward_enabled: Whether backward autograd NVTX hooks are enabled.
    """
    global _NVTX_PUSH_FN, _NVTX_POP_FN
    global _NVTX_FORCE_ENABLE, _NVTX_FORCE_BACKWARD_ENABLE
    prev_push = _NVTX_PUSH_FN
    prev_pop = _NVTX_POP_FN
    prev_enable = _NVTX_FORCE_ENABLE
    prev_bwd_enable = _NVTX_FORCE_BACKWARD_ENABLE
    prev_stack = getattr(_NVTX_STACK_LOCAL, "stack", None)
    _NVTX_PUSH_FN = push_fn
    _NVTX_POP_FN = pop_fn
    _NVTX_FORCE_ENABLE = enabled
    _NVTX_FORCE_BACKWARD_ENABLE = backward_enabled
    _NVTX_STACK_LOCAL.stack = []
    try:
        yield
    finally:
        _NVTX_PUSH_FN = prev_push
        _NVTX_POP_FN = prev_pop
        _NVTX_FORCE_ENABLE = prev_enable
        _NVTX_FORCE_BACKWARD_ENABLE = prev_bwd_enable
        _NVTX_STACK_LOCAL.stack = prev_stack if prev_stack is not None else []


@contextmanager
def nvtx_backward_phase(phase: str) -> Iterator[None]:
    """
    Set the label suffix used for 1st-order backward NVTX ranges.

    During conservative MLIP training, ``torch.autograd.grad`` runs with
    ``phase="ForceBackward"`` while ``scalar_loss.backward()`` runs with
    ``phase="WeightBackward"``. Second-order backward ranges are always labeled
    ``"BackwardBackward"``.

    Args:
        phase: Phase label suffix (e.g. ``"ForceBackward"`` or ``"WeightBackward"``).
    """
    global _CURRENT_BACKWARD_PHASE
    prev_phase = _CURRENT_BACKWARD_PHASE
    _CURRENT_BACKWARD_PHASE = phase
    try:
        yield
    finally:
        _CURRENT_BACKWARD_PHASE = prev_phase


@contextmanager
def record_cuda_nvtx_range(
    name: str,
    synchronize: bool = False,
    enabled: bool | None = None,
) -> Iterator[None]:
    """
    Record a forward-only phase in both PyTorch profiler and CUDA NVTX.

    Args:
        name: NVTX and profiler range name.
        synchronize: If True and ``FAIRCHEM_NVTX_SYNC=1``, synchronize CUDA on
            range entry and exit.
        enabled: Explicit override for whether to emit NVTX ranges. Defaults to
            :func:`is_nvtx_enabled`.
    """
    nvtx_active = is_nvtx_enabled() if enabled is None else enabled
    nvtx_token: int | None = None
    should_synchronize = (
        synchronize and _NVTX_SYNC_ENABLED and torch.cuda.is_available()
    )
    if should_synchronize:
        torch.cuda.synchronize()
    if nvtx_active:
        nvtx_token = _nvtx_push(name)
    try:
        with record_function(name):
            yield
    finally:
        if nvtx_token is not None:
            if should_synchronize:
                torch.cuda.synchronize()
            _nvtx_pop(nvtx_token)


@dataclass
class _NVTXRangeState:
    """
    Shared state coordinating an NVTX push/pop pair across forward, 1st-order
    backward (ForceBackward / WeightBackward), and 2nd-order backward
    (BackwardBackward).
    """

    name: str
    backward_phases: tuple[str, ...] | None = None
    push_has_grad: bool = False
    forward_token: int | None = None
    forward_popped: bool = False
    bwd1_tokens: list[int] = field(default_factory=list)
    bwd2_tokens: list[int] = field(default_factory=list)
    pop_has_bwd2: bool = False


class _NVTXPush(torch.autograd.Function):
    @staticmethod
    def forward(ctx, state: _NVTXRangeState, *args: torch.Tensor):
        ctx.state = state
        state.forward_token = _nvtx_push(state.name)
        return tuple(a.view_as(a) for a in args)

    @staticmethod
    def backward(ctx, *grad_args):
        return _NVTXPushBackward.apply(ctx.state, *grad_args)


class _NVTXPushBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, state: _NVTXRangeState, *args):
        ctx.state = state
        if state.bwd1_tokens:
            _nvtx_pop(state.bwd1_tokens.pop())
        return (
            None,
            *(a.view_as(a) if isinstance(a, torch.Tensor) else a for a in args),
        )

    @staticmethod
    def backward(ctx, *grad_args):
        real_grads = grad_args[1:]
        if ctx.state.pop_has_bwd2 and (
            ctx.state.backward_phases is None
            or "BackwardBackward" in ctx.state.backward_phases
        ):
            token = _nvtx_push(f"{ctx.state.name}: BackwardBackward")
            ctx.state.bwd2_tokens.append(token)
        return (None, *real_grads)


class _NVTXPop(torch.autograd.Function):
    @staticmethod
    def forward(ctx, state: _NVTXRangeState, *args: torch.Tensor):
        ctx.state = state
        if state.forward_token is not None and not state.forward_popped:
            state.forward_popped = True
            _nvtx_pop(state.forward_token)
        return tuple(a.view_as(a) for a in args)

    @staticmethod
    def backward(ctx, *grad_args):
        if torch.is_grad_enabled() and any(
            isinstance(g, torch.Tensor) and g.requires_grad for g in grad_args
        ):
            ctx.state.pop_has_bwd2 = True
        return _NVTXPopBackward.apply(ctx.state, *grad_args)


class _NVTXPopBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, state: _NVTXRangeState, *args):
        ctx.state = state
        phase = _CURRENT_BACKWARD_PHASE
        if state.push_has_grad and (
            state.backward_phases is None or phase in state.backward_phases
        ):
            token = _nvtx_push(f"{state.name}: {phase}")
            state.bwd1_tokens.append(token)
        return (
            None,
            *(a.view_as(a) if isinstance(a, torch.Tensor) else a for a in args),
        )

    @staticmethod
    def backward(ctx, *grad_args):
        real_grads = grad_args[1:]
        if ctx.state.bwd2_tokens:
            _nvtx_pop(ctx.state.bwd2_tokens.pop())
        return (None, *real_grads)


def _apply_to_diff_tensors(
    fn_cls: type[torch.autograd.Function],
    state: _NVTXRangeState,
    args: tuple[Any, ...],
) -> tuple[Any, ...]:
    diff_indices: list[int] = []
    diff_tensors: list[torch.Tensor] = []
    for idx, arg in enumerate(args):
        if isinstance(arg, torch.Tensor) and arg.requires_grad:
            diff_indices.append(idx)
            diff_tensors.append(arg)
    if not diff_tensors:
        return args
    out_diff = fn_cls.apply(state, *diff_tensors)
    result = list(args)
    for idx, tensor in zip(diff_indices, out_diff):
        result[idx] = tensor
    return tuple(result)


class _NVTXRangeScope:
    """
    Scoped helper returned by :func:`nvtx_range_with_backward`.

    Call :meth:`push` with all differentiable inputs entering the block and
    :meth:`pop` with all differentiable outputs leaving the block. If an
    exception is raised before :meth:`pop`, the context manager automatically
    pops the forward NVTX range so the stack stays balanced.
    """

    def __init__(
        self,
        name: str,
        *,
        nvtx_enabled: bool,
        backward_enabled: bool,
        backward_phases: tuple[str, ...] | None = None,
    ) -> None:
        self._state = _NVTXRangeState(
            name=name,
            backward_phases=backward_phases,
        )
        self._nvtx_enabled = nvtx_enabled
        self._backward_enabled = backward_enabled

    def push(self, *args: Any) -> Any:
        """
        Mark block entry and attach backward range-exit hooks to input tensors.
        """
        if not self._nvtx_enabled:
            return args[0] if len(args) == 1 else args

        if (
            self._backward_enabled
            and torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and any(isinstance(a, torch.Tensor) and a.requires_grad for a in args)
        ):
            self._state.push_has_grad = True
            out = _apply_to_diff_tensors(_NVTXPush, self._state, args)
            return out[0] if len(out) == 1 else out

        self._state.forward_token = _nvtx_push(self._state.name)
        return args[0] if len(args) == 1 else args

    def pop(self, *args: Any) -> Any:
        """
        Mark block exit and attach backward range-entry hooks to output tensors.
        """
        if not self._nvtx_enabled:
            return args[0] if len(args) == 1 else args

        if (
            self._state.push_has_grad
            and torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and any(isinstance(a, torch.Tensor) and a.requires_grad for a in args)
        ):
            out = _apply_to_diff_tensors(_NVTXPop, self._state, args)
            return out[0] if len(out) == 1 else out

        if self._state.forward_token is not None and not self._state.forward_popped:
            self._state.forward_popped = True
            _nvtx_pop(self._state.forward_token)
        return args[0] if len(args) == 1 else args

    def close(self) -> None:
        """
        Ensure the forward NVTX range is popped on early return or exception.
        """
        if self._state.forward_token is not None and not self._state.forward_popped:
            self._state.forward_popped = True
            _nvtx_pop(self._state.forward_token)


@contextmanager
def nvtx_range_with_backward(
    name: str,
    enabled: bool | None = None,
    backward_phases: tuple[str, ...] | None = None,
) -> Iterator[_NVTXRangeScope]:
    """
    Record an NVTX range across forward, force/stress backward,
    backward-backward, and weight-backward passes.

    Args:
        name: Base range name (emitted as ``name`` in forward,
            ``"{name}: ForceBackward"`` / ``"{name}: WeightBackward"`` in
            1st-order backward, and ``"{name}: BackwardBackward"`` in
            2nd-order backward).
        enabled: Optional explicit enable override. Defaults to
            :func:`is_nvtx_enabled`.
        backward_phases: Optional allowlist of backward phase names
            (e.g. ``("ForceBackward",)``) for which backward NVTX ranges
            should be emitted. ``None`` emits all backward phases.

    Yields:
        An :class:`_NVTXRangeScope` whose ``push(*inputs)`` and ``pop(*outputs)``
        methods wrap the differentiable tensors crossing the range boundary.
    """
    nvtx_enabled = is_nvtx_enabled() if enabled is None else enabled
    backward_enabled = nvtx_enabled and (
        is_nvtx_backward_enabled() if enabled is None else _NVTX_BACKWARD_ENABLED
    )
    if enabled is not None and _NVTX_FORCE_BACKWARD_ENABLE is not None:
        backward_enabled = nvtx_enabled and _NVTX_FORCE_BACKWARD_ENABLE
    scope = _NVTXRangeScope(
        name,
        nvtx_enabled=nvtx_enabled,
        backward_enabled=backward_enabled,
        backward_phases=backward_phases,
    )
    try:
        with record_function(name):
            yield scope
    finally:
        scope.close()
