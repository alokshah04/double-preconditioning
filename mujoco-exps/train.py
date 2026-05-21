# run_bc_right_precond_sweep.py  (a.k.a. train.py in your request)
# Right-Preconditioning as a Drop-in: AdamW / Muon / SGD / Signum / SPlus on BC
# - Modest tuner grids
# - Scheduler used everywhere EXCEPT DoPe+AdamW (disabled)  (left as cfg switch)
# - EMA on weights; applied only at eval
# - Optional EMA inside the preconditioner (Adam-like beta1/beta2 buffers)
# - Validation loss over expert trajectories per epoch
# - 1.5k-epoch main runs
# - Per-seed train/val losses CSV
# - Reload tuned hparams & skip tuning
# - Multiple tasks/sweeps via CLI
#
# CHANGES (surgical):
#   - Removed SOAP + Dion optional imports/branches
#   - Added Signum + SPlus optimizers (inline, from your provided code, with minor hygiene)
#   - Replaced SOAP -> SPlus, Dion -> Signum in tuning + dfw_humanoid variants
#   - Added support for DoPe+Signum and DoPe+SPlus
#   - Added alias opt="sigplus" (treated as Signum) to match your request for "right+sigplus"
from __future__ import annotations

import os, sys, csv, random, json, contextlib, argparse, time, math
from dataclasses import dataclass, replace
from typing import List, Optional, Dict, Tuple, Sequence, Callable, TypeVar, Any, Iterable
from itertools import product

import numpy as np

# --- typing_extensions compat shim (kept from your file) ---
try:
    import typing_extensions as _typing_extensions
    if not hasattr(_typing_extensions, "deprecated"):
        def _deprecated(reason, *, category=DeprecationWarning, stacklevel=2):
            def decorator(obj):
                return obj
            return decorator
        _typing_extensions.deprecated = _deprecated
    if not hasattr(_typing_extensions, "Self"):
        _typing_extensions.Self = TypeVar("Self")
    sys.modules["typing_extensions"] = _typing_extensions
except ImportError:
    import types
    _typing_extensions = types.ModuleType("typing_extensions")
    def _deprecated(reason, *, category=DeprecationWarning, stacklevel=2):
        def decorator(obj):
            return obj
        return decorator
    _typing_extensions.deprecated = _deprecated
    _typing_extensions.Self = TypeVar("Self")
    sys.modules["typing_extensions"] = _typing_extensions

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR, SequentialLR, LambdaLR
from tqdm.auto import tqdm

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.getcwd(), ".matplotlib"))
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
import matplotlib.pyplot as plt

# Global Plotting Config
plt.rcParams["font.family"] = "monospace"
PRIMARY = np.array([166, 0, 0]) / 255
CONTRARY = np.array([0, 166, 166]) / 255
NEUTRAL_MEDIUM_GREY = np.array([128, 128, 128]) / 255
NEUTRAL_DARK_GREY = np.array([64, 64, 64]) / 255

# Local helpers you already have
from rollout import CollectTrajs, TrajLoader
from eval import rollout_expert, rollout_learned

# --- Optional: Muon (your impl) ---
try:
    from muon import SingleDeviceMuonWithAuxAdam
    MUON_AVAILABLE = True
except Exception as e:
    print("[WARN] MuonWithAuxAdam not importable:", e)
    MUON_AVAILABLE = False


# -------------------------
# New: Signum + SPlus (inline)
# -------------------------
from typing import Optional as _Optional, Callable as _Callable


class Signum(Optimizer):
    r"""Implements the Signum optimizer.

    Paper: https://arxiv.org/abs/1711.05101

    With momentum:
        m_t = beta * m_{t-1} + (1 - beta) * g_t
        p   = p - lr * sign(m_t)

    Without momentum:
        p   = p - lr * sign(g_t)

    Weight decay:
      - decoupled_weight_decay=False: L2 penalty added to gradient
      - decoupled_weight_decay=True : AdamW-style decoupled WD

    Args:
        lr (float): learning rate
        momentum (float): beta in [0, 1). Set 0 to disable.
        weight_decay (float): WD coefficient
        decoupled_weight_decay (bool): AdamW-style decoupled WD if True
    """
    def __init__(
        self,
        params,
        lr: float = 1e-2,
        momentum: float = 0.9,
        weight_decay: float = 0.0,
        decoupled_weight_decay: bool = False,
        **kwargs,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if momentum < 0.0 or momentum >= 1.0:
            raise ValueError(f"Invalid momentum value: {momentum} (expected in [0, 1))")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")

        defaults = dict(
            lr=float(lr),
            momentum=float(momentum),
            weight_decay=float(weight_decay),
            decoupled_weight_decay=bool(decoupled_weight_decay),
        )
        super().__init__(params, defaults)

    def __setstate__(self, state):
        super().__setstate__(state)

    @torch.no_grad()
    def step(self, closure: _Optional[_Callable[[], torch.Tensor]] = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            weight_decay = group["weight_decay"]
            decoupled_wd = group.get("decoupled_weight_decay", False)

            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError("Signum does not support sparse gradients.")

                grad = p.grad

                # Decoupled weight decay (AdamW-style)
                if decoupled_wd and weight_decay != 0.0:
                    p.mul_(1.0 - lr * weight_decay)

                # Coupled weight decay (L2 penalty added to gradient)
                if (not decoupled_wd) and weight_decay != 0.0:
                    grad = grad.add(p, alpha=weight_decay)

                if momentum != 0.0:
                    state = self.state[p]
                    buf = state.get("momentum_buffer", None)
                    if buf is None:
                        buf = torch.zeros_like(p, memory_format=torch.preserve_format)
                        state["momentum_buffer"] = buf
                    buf.mul_(momentum).add_(grad, alpha=(1.0 - momentum))
                    update = buf.sign()
                else:
                    update = grad.sign()

                p.add_(update, alpha=-lr)

        return loss


class SPlus(Optimizer):
    def __init__(
        self,
        params: Any,
        lr: float = 1e-1,
        b1: float = 0.9,
        b2: float = 0.999,
        ema_rate: float = 0.999,
        inverse_every: int = 100,
        eps: float = 1e-30,
        weight_decay: float = 1e-2,
        max_dim: int = 10000,
        nonstandard_constant: float = 0.001,
    ):
        defaults = dict(
            lr=lr,
            b1=b1,
            b2=b2,
            ema_rate=ema_rate,
            inverse_every=inverse_every,
            weight_decay=weight_decay,
            eps=eps,
            max_dim=max_dim,
            nonstandard_constant=nonstandard_constant,
        )
        super().__init__(params, defaults)

    def __setstate__(self, state):
        super().__setstate__(state)
        for group in self.param_groups:
            for p in group["params"]:
                p_state = self.state.get(p, None)
                if p_state and "step" in p_state:
                    step_val = float(p_state["step"])
                    p_state["step"] = torch.tensor(step_val, device=p.device)

    @torch.no_grad()
    def eval(self):  # Sets parameters to EMA values for evaluation.
        for group in self.param_groups:
            if 'train_mode' in group:
                train_mode = group['train_mode']
                ema_rate = group['ema_rate']
                if train_mode:
                    for p in group['params']:
                        state = self.state[p]
                        state['param_buffer'] = p.clone()
                        p.lerp_(state['ema'], 1)
                        p.mul_(1 / (1 - ema_rate ** state['step']))
                    group['train_mode'] = False

    @torch.no_grad()
    def train(self):  # Resets parameters back from buffer.
        for group in self.param_groups:
            if 'train_mode' in group:
                train_mode = group['train_mode']
                if not train_mode:
                    for p in group['params']:
                        state = self.state[p]
                        if 'param_buffer' in state:
                            p.lerp_(state['param_buffer'], 1)
                            del state['param_buffer']
                    group['train_mode'] = True

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad  # no .data

                state = self.state[p]
                if len(state) == 0:  # Initialization
                    state["step"] = torch.tensor(0.0, device=p.device)
                    state['momentum'] = torch.zeros_like(p)
                    state['ema'] = torch.zeros_like(p)
                    group['train_mode'] = True
                    if len(p.shape) == 2:
                        state['sides'] = [torch.zeros((d, d), device=p.device) if d < group['max_dim'] else None for d in p.shape]
                        state['q_sides'] = [torch.eye(d, device=p.device) if d < group['max_dim'] else None for d in p.shape]

                # Shape-dependent scaling
                if len(p.shape) != 2 or p.shape[0] > group['max_dim'] or p.shape[1] > group['max_dim']:
                    scaled_lr = group['lr'] * group['nonstandard_constant']
                else:
                    scaled_lr = group['lr'] * (2 / (p.shape[0] + p.shape[1]))

                # Main splus update
                state['step'] += 1
                m = state['momentum']
                m.lerp_(grad, 1 - group["b1"])

                if len(p.shape) == 2:
                    m_local = m
                    if state['q_sides'][0] is not None:
                        m_local = state['q_sides'][0].T @ m_local
                    if state['q_sides'][1] is not None:
                        m_local = m_local @ state['q_sides'][1]

                    if state['sides'][0] is not None:
                        state['sides'][0] = torch.lerp(state['sides'][0], grad @ grad.T, 1 - group['b2'])
                    if state['sides'][1] is not None:
                        state['sides'][1] = torch.lerp(state['sides'][1], grad.T @ grad, 1 - group['b2'])

                    u = torch.sign(m_local)

                    if state['q_sides'][0] is not None:
                        u = state['q_sides'][0] @ u
                    if state['q_sides'][1] is not None:
                        u = u @ state['q_sides'][1].T

                    # Every `inverse_every` steps, update eigendecompositions.
                    if state['step'] == 1 or (int(state['step'].item()) % int(group['inverse_every']) == 0):
                        if state['sides'][0] is not None:
                            _, eigvecs = torch.linalg.eigh(state['sides'][0] + group['eps'] * torch.eye(state['sides'][0].shape[0], device=p.device))
                            state['q_sides'][0] = eigvecs
                        if state['sides'][1] is not None:
                            _, eigvecs = torch.linalg.eigh(state['sides'][1] + group['eps'] * torch.eye(state['sides'][1].shape[0], device=p.device))
                            state['q_sides'][1] = eigvecs
                else:
                    u = torch.sign(m)

                p.add_(u, alpha=-scaled_lr)
                state['ema'].lerp_(p, 1 - group['ema_rate'])
                p.mul_(1 - scaled_lr * group["weight_decay"])

        return loss


# -------------------------
# AdaMuon Optimizer (replaces SPlus for 2D params, uses AdamW for embed/head)
# -------------------------
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int) -> torch.Tensor:
    """
    Newton-Schulz iteration for computing the matrix sign function.
    Used by AdaMuon for orthogonalization.
    """
    assert G.ndim >= 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT

    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X

    if G.size(-2) > G.size(-1):
        X = X.mT
    return X


class AdaMuon(Optimizer):
    """
    AdaMuon optimizer: combines Muon-style Newton-Schulz orthogonalization with
    adaptive scaling. Designed for 2D parameters; use AdamW for embeddings/head.

    For single-GPU usage, pass rank=0 and world_size=1.
    """
    def __init__(
        self,
        params,
        lr: float = 0.02,
        weight_decay: float = 0.01,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        eps: float = 1e-8,
        rank: int = 0,
        world_size: int = 1,
    ):
        self.rank = rank
        self.world_size = world_size
        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            eps=eps,
        )
        params_list: List[torch.Tensor] = [*params]
        param_groups = []

        # Group parameters by size for efficient all_gather (if distributed)
        for size in {p.numel() for p in params_list}:
            group_params = [p for p in params_list if p.numel() == size]
            if world_size > 1:
                buf = torch.empty(world_size, size, dtype=torch.bfloat16, device="cuda")
                group = dict(
                    params=group_params,
                    update_buffer=buf,
                    update_buffer_views=[buf[i] for i in range(world_size)],
                )
            else:
                # Single GPU: no need for gather buffers
                group = dict(params=group_params, update_buffer=None, update_buffer_views=None)
            param_groups.append(group)

        super().__init__(param_groups, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            params: List[torch.Tensor] = group["params"]
            eps = group["eps"]
            lr = group["lr"]
            wd = group["weight_decay"]
            momentum = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]

            if self.world_size == 1:
                # Single GPU path (no distributed)
                for p in params:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]

                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)

                    buf: torch.Tensor = state["momentum_buffer"]
                    buf.mul_(momentum).add_(g)

                    g = g.add(buf, alpha=momentum) if nesterov else buf

                    # Reshape for Newton-Schulz if 4D (conv)
                    orig_shape = g.shape
                    if g.ndim == 4:
                        g = g.view(len(g), -1)

                    g = zeropower_via_newtonschulz5(torch.sign(g), steps=ns_steps)

                    if "v_buffer" not in state:
                        state["v_buffer"] = torch.zeros_like(g.flatten())
                    v = state["v_buffer"]

                    g_flat = g.flatten()
                    v.mul_(momentum).addcmul_(g_flat, g_flat, value=(1 - momentum))
                    g_flat = g_flat.div(v.sqrt().add(eps))

                    # Scale by sqrt(fan_in * fan_out)
                    scale = 0.2 * (min(p.shape) * max(p.shape)) ** 0.5 / (g_flat.norm() + eps)
                    g_flat.mul_(scale)

                    # Apply update with weight decay
                    p.mul_(1 - lr * wd)
                    p.add_(g_flat.view(orig_shape).to(p.dtype), alpha=-lr)
            else:
                # Distributed path (original AdaMuon logic)
                import torch.distributed as dist
                update_buffer: torch.Tensor = group["update_buffer"]
                update_buffer_views: List[torch.Tensor] = group["update_buffer_views"]
                handle = None
                params_world = None

                def update_prev():
                    handle.wait()
                    for p_world, g_world in zip(params_world, update_buffer_views):
                        p_world.mul_(1 - lr * wd)
                        p_world.add_(g_world.view_as(p_world), alpha=-lr)

                for base_i in range(len(params))[:: self.world_size]:
                    if base_i + self.rank < len(params):
                        p = params[base_i + self.rank]
                        g = p.grad
                        assert g is not None

                        state = self.state[p]

                        if "momentum_buffer" not in state:
                            state["momentum_buffer"] = torch.zeros_like(g)

                        buf: torch.Tensor = state["momentum_buffer"]
                        buf.mul_(momentum).add_(g)

                        g = g.add(buf, alpha=momentum) if nesterov else buf

                        if g.ndim == 4:
                            g = g.view(len(g), -1)

                        g = zeropower_via_newtonschulz5(torch.sign(g), steps=ns_steps).flatten()

                        if "v_buffer" not in state:
                            state["v_buffer"] = torch.zeros_like(g)
                        v = state["v_buffer"]

                        v.mul_(momentum).addcmul_(g, g, value=(1 - momentum))
                        g = g.div(v.sqrt().add(eps))

                        scale = 0.2 * (min(p.shape) * max(p.shape)) ** 0.5 / (g.norm() + eps)
                        g.mul_(scale)

                        g = g.to(update_buffer.dtype)
                    else:
                        g = update_buffer_views[self.rank]

                    if base_i > 0:
                        update_prev()

                    handle = dist.all_gather_into_tensor(update_buffer, g, async_op=True)
                    params_world = params[base_i : base_i + self.world_size]

                update_prev()

        return loss


def configure_adamuon_optimizers(
    model: nn.Module,
    lr: float = 6e-4,
    weight_decay: float = 0.1,
    momentum: float = 0.95,
    betas: Tuple[float, float] = (0.9, 0.95),
    ns_steps: int = 5,
    eps: float = 1e-8,
    device: torch.device = None,
    exclude_embed_head: bool = True,
) -> Tuple[Optimizer, Optional[Optimizer]]:
    """
    Configure AdaMuon + AdamW optimizers following the standard pattern:
    - AdaMuon for 2D params (hidden layers)
    - AdamW for embeddings, head, and 1D params (biases, norms)

    Returns (adamw_optimizer, adamuon_optimizer) or (adamuon_optimizer, None) if not excluding embed/head.
    """
    # Separate parameters
    nodecay_params = []  # 1D params (biases, norms)
    twoD_params = []     # 2D params for AdaMuon
    decay_params = []    # embed/head params for AdamW

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        if param.ndim < 2:
            nodecay_params.append(param)
        elif exclude_embed_head and any(k in name.lower() for k in ('embed', 'wte', 'lm_head', 'head')):
            decay_params.append(param)
        else:
            twoD_params.append(param)

    # Get rank/world_size from environment or default to single GPU
    try:
        rank = int(os.environ.get('RANK', 0))
        world_size = int(os.environ.get('WORLD_SIZE', 1))
    except:
        rank = 0
        world_size = 1

    # Create AdaMuon for 2D params
    adamuon_opt = None
    if twoD_params:
        adamuon_opt = AdaMuon(
            twoD_params,
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            ns_steps=ns_steps,
            eps=eps,
            rank=rank,
            world_size=world_size,
        )

    # Create AdamW for embed/head and 1D params
    adamw_groups = []
    if decay_params:
        adamw_groups.append({'params': decay_params, 'weight_decay': weight_decay})
    if nodecay_params:
        adamw_groups.append({'params': nodecay_params, 'weight_decay': 0.0})

    adamw_opt = None
    if adamw_groups:
        adamw_opt = torch.optim.AdamW(adamw_groups, lr=lr, betas=betas)

    print(f"[AdaMuon] 2D params: {sum(p.numel() for p in twoD_params):,}")
    print(f"[AdaMuon] Embed/head params: {sum(p.numel() for p in decay_params):,}")
    print(f"[AdaMuon] 1D params (no decay): {sum(p.numel() for p in nodecay_params):,}")

    return adamw_opt, adamuon_opt


# -------------------------
# Device & Seeding
# -------------------------
def pick_device():
    """
    Chooses device with optional override via the SWEEP_DEVICE env var.
    Examples: SWEEP_DEVICE=cuda:1 or cpu. Falls back to cuda:0 if available.
    """
    requested = os.getenv("SWEEP_DEVICE")
    if requested:
        try:
            dev = torch.device(requested)
            if dev.type == "cuda":
                if not torch.cuda.is_available():
                    raise RuntimeError("CUDA not available")
                if dev.index is not None and dev.index >= torch.cuda.device_count():
                    raise RuntimeError(f"Requested GPU index {dev.index} >= device count {torch.cuda.device_count()}")
            return dev
        except Exception as exc:
            print(f"[WARN] Ignoring SWEEP_DEVICE={requested!r}: {exc}")
    if torch.cuda.is_available():
        return torch.device('cuda:0')
    return torch.device('cpu')

DEVICE = pick_device()
print("Device:", DEVICE)

def set_seed_all(seed: int):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

try:
    torch.set_float32_matmul_precision("high")
except Exception:
    pass


# -------------------------
# Models (ResMLP + Plain MLP baseline)
# -------------------------
class ResidualLayer(nn.Module):
    def __init__(self, in_dim, out_dim,
                 activation: Callable[[], nn.Module] = nn.GELU,
                 use_layernorm: bool = True,
                 init_skip: float = 1.0):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)
        self.act = activation()
        self.use_ln = use_layernorm
        self.ln = nn.LayerNorm(in_dim) if use_layernorm else nn.Identity()
        self.beta = nn.Parameter(torch.tensor(float(init_skip)))
        self.skip_proj = nn.Identity() if in_dim == out_dim else nn.Linear(in_dim, out_dim, bias=False)

        nn.init.kaiming_uniform_(self.lin.weight, a=0.0)
        nn.init.zeros_(self.lin.bias)
        if isinstance(self.skip_proj, nn.Linear):
            nn.init.zeros_(self.skip_proj.weight)

    def forward(self, x):
        h = self.ln(x) if self.use_ln else x
        out = self.act(self.lin(h))
        return self.skip_proj(x) + self.beta * out

class ResidualMLP(nn.Module):
    def __init__(self, dims: Sequence[int], output_dim: int,
                 activation: Callable[[], nn.Module] = nn.GELU,
                 use_layernorm: bool = True,
                 init_skip: float = 1.0):
        super().__init__()
        assert len(dims) >= 2
        self.layers = nn.ModuleList([
            ResidualLayer(dims[i], dims[i+1], activation, use_layernorm, init_skip)
            for i in range(len(dims)-1)
        ])
        self.head = nn.Linear(dims[-1], output_dim)
        self.embed = nn.Identity()
        self.body  = nn.Sequential(*self.layers)

    def forward(self, x):
        h = x
        for layer in self.layers:
            h = layer(h)
        return self.head(h)

class PlainMLP(nn.Module):
    def __init__(self, od: int, ad: int, h=512, L=3, act=nn.GELU):
        super().__init__()
        dims = [od] + [h]*L
        self.fcs = nn.ModuleList([nn.Linear(dims[i], dims[i+1]) for i in range(L)])
        self.act = act()
        self.out = nn.Linear(h, ad)
        self.embed = nn.Identity()
        self.body = nn.Sequential(*self.fcs)

    def forward(self, x):
        h = x
        for fc in self.fcs:
            h = self.act(fc(h))
        return self.out(h)


# -------------------------
# Right preconditioning hooks & wrapper (Linear/Conv2d/Embedding)
# + Optional EMA buffers for grads/stats
# -------------------------
def _symmetrize(M: torch.Tensor) -> torch.Tensor:
    return 0.5*(M + M.t())

@torch.no_grad()
def _safe_cholesky_solve(A: torch.Tensor, B: torch.Tensor, jitter: float, max_backoff: int):
    """
    Solve A X = B using Cholesky with jitter backoff.
    Returns (X, final_jitter, is_fallback).
    A: [D,D], B: [D,K]
    """
    I = torch.eye(A.shape[0], device=A.device, dtype=A.dtype)
    cur_jitter = float(jitter)
    is_fallback = False
    for _ in range(int(max_backoff) + 1):
        try:
            L = torch.linalg.cholesky(A + cur_jitter * I, upper=False)
            if not torch.isfinite(L).all():
                raise RuntimeError("non-finite cholesky factor")
            return torch.cholesky_solve(B, L, upper=False), cur_jitter, is_fallback
        except Exception:
            cur_jitter = max(cur_jitter * 10.0, 1e-12)
    d = torch.diagonal(A).clamp_min(1e-12)
    is_fallback = True
    return B / d.unsqueeze(-1), cur_jitter, is_fallback

@torch.no_grad()
def _rank1_diag_inv_apply(G: torch.Tensor,
                          mu: torch.Tensor,
                          diag_var: torch.Tensor,
                          damping: float,
                          eps: float = 1e-12) -> torch.Tensor:
    Dlam = torch.clamp(diag_var + damping, min=eps)
    Dinv = 1.0 / Dlam
    v = Dinv * mu
    denom = 1.0 + torch.dot(mu, v)
    if not torch.isfinite(denom) or denom <= eps:
        return G * Dinv.unsqueeze(0)
    GD = G * Dinv.unsqueeze(0)
    t = torch.mv(GD, mu)
    corr = (t / denom).unsqueeze(1) * v.unsqueeze(0)
    return GD - corr

@torch.no_grad()
def _rankk_diag_inv_apply(G_flat: torch.Tensor,
                          diag_var: torch.Tensor,
                          damping: float,
                          eigvecs: torch.Tensor,
                          eigvals: torch.Tensor,
                          eps: float = 1e-12) -> torch.Tensor:
    Dlam = torch.clamp(diag_var + damping, min=eps)
    Dinv = 1.0 / Dlam
    if eigvecs.numel() == 0 or eigvals.numel() == 0:
        return G_flat * Dinv.unsqueeze(0)

    eigvecs = eigvecs.contiguous()
    Lambda = torch.clamp(eigvals, min=eps)
    DinvU = Dinv.unsqueeze(1) * eigvecs                     # [D, k]
    M = torch.diag(1.0 / Lambda).to(G_flat.device, dtype=G_flat.dtype) + torch.matmul(eigvecs.t(), DinvU)

    xD = G_flat * Dinv.unsqueeze(0)                         # [R, D]
    Ut_xD = torch.matmul(eigvecs.t(), xD.t())               # [k, R]
    try:
        sol = torch.linalg.solve(M, Ut_xD)                  # [k, R]
    except RuntimeError:
        sol = torch.linalg.solve(M + eps * torch.eye(M.shape[0], device=M.device, dtype=M.dtype), Ut_xD)
    corr = torch.matmul(DinvU, sol).t()                     # [R, D]
    return xD - corr


class _RightHooks(nn.Module):
    """
    Captures per-layer inputs for right-preconditioning.
    Supports nn.Linear, nn.Conv2d, nn.Embedding.

    exclude_names: skip modules whose qualified name contains any tag
    exclude_modules: skip specific module objects
    """
    def __init__(self, *, exclude_names: List[str] = (), exclude_modules: Iterable[nn.Module] = ()):
        super().__init__()
        self.layers: List[nn.Module] = []
        self._handles = []
        self.exclude_names = set(exclude_names)
        self.exclude_modules = set(exclude_modules)

    def _skip(self, name: str, mod: nn.Module) -> bool:
        if mod in self.exclude_modules:
            return True
        if any(tag in name for tag in self.exclude_names):
            return True
        return False

    def _flatten_in(self, m: nn.Module, x: torch.Tensor) -> Optional[torch.Tensor]:
        if isinstance(m, nn.Embedding):
            return x.reshape(-1)
        if isinstance(m, nn.Linear):
            if x.ndim < 2:
                return None
            return x.reshape(-1, x.shape[-1])
        if isinstance(m, nn.Conv2d):
            n, c, h, w = x.shape
            return x.permute(0, 2, 3, 1).reshape(n*h*w, c)
        return None

    def attach(self, model: nn.Module):
        for name, m in model.named_modules():
            if not isinstance(m, (nn.Linear, nn.Conv2d, nn.Embedding)):
                continue
            if self._skip(name, m):
                continue
            W = getattr(m, "weight", None)
            if W is None or (not W.requires_grad):
                continue

            self.layers.append(m)

            def make_fwd_pre(layer_name: str):
                def fwd_pre(mod, inp, _kwargs):
                    x = inp[0][0] if isinstance(inp[0], (list, tuple)) else inp[0]
                    mod._pc_x = self._flatten_in(mod, x.detach())
                    mod._pc_name = layer_name
                return fwd_pre

            self._handles.append(m.register_forward_pre_hook(make_fwd_pre(name), with_kwargs=True))
        return self

    def close(self):
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles.clear()


class RightPrecondWrapper(Optimizer):
    """
    Wrap a base optimizer; right-precondition weight grads.

    Supports:
      - approx_mode: 'cholesky' | 'diag' | 'rank1' | 'rankk'
      - precond_mode: 'pre' (modify grad before base step) | 'post' (modify update after base step)
      - EMA inside preconditioner:
          beta1 for gradients (exp_avg)
          beta2 for stats (exp_Sin / exp_mu / exp_m2 / exp_counts)

    Post-step preconditioning (precond_mode='post') is more principled for sign-based
    optimizers like SPlus: it preserves the optimizer's internal geometry learning
    while shaping the final step direction.
    """
    def __init__(self,
        model: nn.Module,
        base_optimizer: Optimizer,
        *,
        damping: float = 1e-4,
        damping_mode: str = 'trace',              # 'trace' | 'constant'
        jitter_scale: float = 1e-4,
        max_backoff: int = 3,
        approx_diag: bool = False,                # if True force diag
        approx_mode: str = 'cholesky',            # 'cholesky'|'diag'|'rank1'|'rankk'
        rank_k: int = 8,                          # for rankk
        weight_decay: float = 0.0,
        decay_bias: bool = False,
        device: Optional[torch.device] = None,

        exclude_names: List[str] = (),
        exclude_modules: Iterable[nn.Module] = (),

        use_ema: bool = False,
        ema_betas: Tuple[float, float] = (0.95, 0.95),
        ema_bias_correction: bool = True,
        ema_dtype: torch.dtype = torch.float32,
        ema_eps: float = 1e-12,

        # Post-step preconditioning options
        precond_mode: str = 'pre',                # 'pre' | 'post'
        normalize_update: bool = True,            # RMS-normalize post-precond update
        blend_lambda: float = 1.0,                # blend: (1-λ)*U_base + λ*U_precond
        log_diagnostics: bool = False,            # log cosine sim, RMS ratio
    ):
        self.base_optimizer = base_optimizer
        old_state = base_optimizer.state
        super().__init__(base_optimizer.param_groups, base_optimizer.defaults)
        base_optimizer.state = old_state

        assert damping_mode in ('trace', 'constant')
        assert approx_mode in ('cholesky', 'diag', 'rank1', 'rankk')

        self.model = model
        self.damping = float(damping)
        self.damping_mode = damping_mode
        self.jitter_scale = float(jitter_scale)
        self.max_backoff = int(max_backoff)
        self.approx_diag = bool(approx_diag)
        self.approx_mode = approx_mode
        self.rank_k = max(0, int(rank_k))
        self.weight_decay = float(weight_decay)
        self.decay_bias = bool(decay_bias)
        self.device_override = device

        self._hooks = _RightHooks(exclude_names=exclude_names, exclude_modules=exclude_modules).attach(model)
        self._last_log: Optional[Dict] = None

        # EMA state
        self.use_ema = bool(use_ema)
        b1, b2 = ema_betas
        assert 0.0 <= b1 < 1.0 and 0.0 <= b2 < 1.0
        self.ema_beta1 = float(b1)
        self.ema_beta2 = float(b2)
        self.ema_bias_correction = bool(ema_bias_correction)
        self.ema_dtype = ema_dtype
        self.ema_eps = float(ema_eps)
        self._pc_state: Dict[torch.Tensor, Dict[str, torch.Tensor]] = {}

        if any(g.get("weight_decay", 0.0) for g in self.base_optimizer.param_groups):
            print("[RightPrecondWrapper] WARNING: set base optimizer weight_decay=0; wrapper applies decoupled WD.")

        # Post-step preconditioning settings
        assert precond_mode in ('pre', 'post'), f"precond_mode must be 'pre' or 'post', got {precond_mode}"
        self.precond_mode = precond_mode
        self.normalize_update = bool(normalize_update)
        self.blend_lambda = float(blend_lambda)
        self.log_diagnostics = bool(log_diagnostics)

        if precond_mode == 'post':
            print(f"[RightPrecondWrapper] Using POST-step preconditioning (normalize={normalize_update}, blend_λ={blend_lambda})")

    @property
    def state(self):
        return self.base_optimizer.state

    @state.setter
    def state(self, state):
        self.base_optimizer.state = state

    @property
    def param_groups(self):
        return self.base_optimizer.param_groups

    @param_groups.setter
    def param_groups(self, param_groups):
        self.base_optimizer.param_groups = param_groups

    @property
    def defaults(self):
        return self.base_optimizer.defaults

    @defaults.setter
    def defaults(self, defaults):
        self.base_optimizer.defaults = defaults

    def add_param_group(self, param_group):
        self.base_optimizer.add_param_group(param_group)

    def _get_ema_step(self, W: torch.Tensor) -> int:
        st = self._pc_state.setdefault(W, {})
        step = int(st.get("pc_ema_step", 0)) + 1
        st["pc_ema_step"] = step
        return step

    def _bias_correct(self, t: torch.Tensor, beta: float, step: int) -> torch.Tensor:
        if not self.ema_bias_correction:
            return t
        denom = 1.0 - (beta ** step)
        denom = max(float(denom), self.ema_eps)
        return t / denom

    def _apply_right_precond(self, M_flat: torch.Tensor, X: torch.Tensor, W: torch.Tensor,
                              dev: torch.device, update_ema: bool = True) -> torch.Tensor:
        """
        Apply right-preconditioning to a matrix M_flat (shape [R, D]).
        X is the activation batch, W is the weight (for EMA state lookup).
        Returns the preconditioned matrix (same shape as M_flat).
        """
        Xd = X.to(dev)
        N = max(1, Xd.shape[0])

        mu_b = Xd.mean(dim=0)
        diagE2_b = (Xd * Xd).mean(dim=0)
        var_b = torch.clamp(diagE2_b - mu_b * mu_b, min=0.0)
        tr_b = diagE2_b.sum().item()

        lam_b = (self.damping * tr_b) if self.damping_mode == 'trace' else self.damping
        mode = 'diag' if self.approx_diag else self.approx_mode

        if not self.use_ema:
            if mode == 'diag':
                inv = 1.0 / torch.clamp(var_b + lam_b, min=1e-12)
                return M_flat * inv.unsqueeze(0)
            elif mode == 'rank1':
                return _rank1_diag_inv_apply(M_flat, mu_b, var_b, lam_b)
            elif mode == 'rankk':
                rank_k = min(self.rank_k, mu_b.numel())
                if rank_k <= 0:
                    inv = 1.0 / torch.clamp(var_b + lam_b, min=1e-12)
                    return M_flat * inv.unsqueeze(0)
                else:
                    X_centered = Xd - mu_b
                    scale = math.sqrt(float(max(1, N)))
                    X_hat = X_centered / scale
                    q = int(max(rank_k + 4, rank_k * 1.5))
                    q = min(q, X_hat.shape[1])
                    if q < rank_k:
                        q = rank_k
                    _, S, V = torch.svd_lowrank(X_hat, q=q, niter=2)
                    rank_k = min(rank_k, S.shape[0])
                    eigvecs = V[:, :rank_k].contiguous()
                    eigvals = S[:rank_k] ** 2
                    return _rankk_diag_inv_apply(M_flat, var_b, lam_b, eigvecs, eigvals)
            else:  # cholesky
                Sin = _symmetrize((Xd.t() @ Xd) / float(N))
                I = torch.eye(Sin.shape[0], device=Sin.device, dtype=Sin.dtype)
                alpha = self.jitter_scale * (tr_b if self.damping_mode == 'trace' else 1.0)
                for _ in range(self.max_backoff + 1):
                    try:
                        L = torch.linalg.cholesky(Sin + (lam_b + alpha) * I, upper=False)
                        return torch.cholesky_solve(M_flat.t(), L, upper=False).t()
                    except torch._C._LinAlgError:
                        alpha = max(1e-12, alpha * 10.0 if alpha > 0 else 1e-12)
                # fallback to diag
                inv = 1.0 / torch.clamp(torch.diagonal(Sin) + lam_b, min=1e-12)
                return M_flat * inv.unsqueeze(0)

        # EMA path
        step_i = self._get_ema_step(W) if update_ema else self._pc_state.get(W, {}).get("pc_ema_step", 1)
        st = self._pc_state.setdefault(W, {})

        if mode in ('diag', 'rank1'):
            mu_b2 = mu_b.to(self.ema_dtype)
            m2_b2 = diagE2_b.to(self.ema_dtype)

            if "pc_exp_mu" not in st or st["pc_exp_mu"].shape != mu_b2.shape:
                st["pc_exp_mu"] = torch.zeros_like(mu_b2, device=dev, dtype=self.ema_dtype)
                st["pc_exp_m2"] = torch.zeros_like(m2_b2, device=dev, dtype=self.ema_dtype)
            exp_mu = st["pc_exp_mu"]
            exp_m2 = st["pc_exp_m2"]
            if update_ema:
                exp_mu.mul_(self.ema_beta2).add_(mu_b2, alpha=(1.0 - self.ema_beta2))
                exp_m2.mul_(self.ema_beta2).add_(m2_b2, alpha=(1.0 - self.ema_beta2))

            mu_hat = self._bias_correct(exp_mu, self.ema_beta2, step_i)
            m2_hat = self._bias_correct(exp_m2, self.ema_beta2, step_i)
            var_hat = torch.clamp(m2_hat - mu_hat * mu_hat, min=0.0)
            tr_hat = float(m2_hat.sum().item())
            lam = (self.damping * tr_hat) if self.damping_mode == 'trace' else self.damping

            if mode == 'diag':
                inv = 1.0 / torch.clamp(var_hat.to(M_flat.dtype) + lam, min=self.ema_eps)
                return M_flat * inv.unsqueeze(0)
            else:
                return _rank1_diag_inv_apply(M_flat, mu_hat.to(M_flat.dtype), var_hat.to(M_flat.dtype), lam, eps=self.ema_eps)

        elif mode == 'rankk':
            Xw = Xd.to(self.ema_dtype)
            Sin_b = _symmetrize((Xw.t() @ Xw) / float(N))
            if "pc_exp_Sin" not in st or st["pc_exp_Sin"].shape != Sin_b.shape:
                st["pc_exp_Sin"] = torch.zeros_like(Sin_b, device=dev, dtype=self.ema_dtype)
            exp_Sin = st["pc_exp_Sin"]
            if update_ema:
                exp_Sin.mul_(self.ema_beta2).add_(Sin_b, alpha=(1.0 - self.ema_beta2))

            Sin_hat = self._bias_correct(exp_Sin, self.ema_beta2, step_i)
            diagE2 = torch.diagonal(Sin_hat).clamp_min(0.0)
            tr = float(torch.trace(Sin_hat).item())
            lam = (self.damping * tr) if self.damping_mode == 'trace' else self.damping

            k = min(self.rank_k, Sin_hat.shape[0])
            if k <= 0:
                inv = 1.0 / torch.clamp(diagE2.to(M_flat.dtype) + lam, min=self.ema_eps)
                return M_flat * inv.unsqueeze(0)
            else:
                evals, evecs = torch.linalg.eigh(Sin_hat)
                evals = evals[-k:].clamp_min(self.ema_eps)
                evecs = evecs[:, -k:].contiguous()
                return _rankk_diag_inv_apply(M_flat, diagE2.to(M_flat.dtype), lam, evecs.to(M_flat.dtype), evals.to(M_flat.dtype), eps=self.ema_eps)

        else:  # cholesky with EMA
            Xw = Xd.to(self.ema_dtype)
            Sin_b = _symmetrize((Xw.t() @ Xw) / float(N))
            if "pc_exp_Sin" not in st or st["pc_exp_Sin"].shape != Sin_b.shape:
                st["pc_exp_Sin"] = torch.zeros_like(Sin_b, device=dev, dtype=self.ema_dtype)
            exp_Sin = st["pc_exp_Sin"]
            if update_ema:
                exp_Sin.mul_(self.ema_beta2).add_(Sin_b, alpha=(1.0 - self.ema_beta2))

            Sin_hat = self._bias_correct(exp_Sin, self.ema_beta2, step_i)
            tr = float(torch.trace(Sin_hat).item())
            lam = (self.damping * tr) if self.damping_mode == 'trace' else self.damping

            jitter = self.jitter_scale * (tr if self.damping_mode == 'trace' else 1.0)
            A = Sin_hat + lam * torch.eye(Sin_hat.shape[0], device=dev, dtype=self.ema_dtype)
            A32 = A.to(torch.float32)
            Gsolve, _, _ = _safe_cholesky_solve(A32, M_flat.t().to(torch.float32), jitter, self.max_backoff)
            return Gsolve.t().to(M_flat.dtype)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        # Store parameters before the step
        before = {p: p.detach().clone()
                  for group in self.base_optimizer.param_groups
                  for p in group['params'] if p.grad is not None}

        logs = dict(total_grad_norm=0.0, total_precond_norm=0.0, update_norm=0.0,
                    cosine_sim=0.0, rms_ratio=0.0, n_layers=0)

        # Build weight -> (module, X) mapping for post-step preconditioning
        weight_to_module_x = {}
        for m in self._hooks.layers:
            W = getattr(m, 'weight', None)
            X = getattr(m, '_pc_x', None)
            if W is not None and X is not None:
                weight_to_module_x[W] = (m, X)

        # ============ PRE-STEP PRECONDITIONING (original behavior) ============
        if self.precond_mode == 'pre':
            for m in self._hooks.layers:
                W = getattr(m, 'weight', None)
                gW = getattr(W, 'grad', None)
                if W is None or gW is None:
                    continue

                X = getattr(m, '_pc_x', None)
                if X is None:
                    continue

                dev = self.device_override or gW.device

                # Embedding: frequency scaling (same as before)
                if isinstance(m, nn.Embedding):
                    idx = X.to(torch.int64)
                    counts = torch.bincount(idx, minlength=W.shape[0]).to(device=dev)

                    if not self.use_ema:
                        counts_f = counts.to(gW.dtype, device=gW.device)
                        inv_freq = (counts_f + self.damping).clamp_min(0).pow(-1.0)
                        scaler = torch.where(counts_f > 0, inv_freq, torch.ones_like(inv_freq))
                        gW.mul_(scaler.unsqueeze(-1))
                    else:
                        step_i = self._get_ema_step(W)
                        st = self._pc_state.setdefault(W, {})

                        if "pc_exp_avg" not in st or st["pc_exp_avg"].shape != gW.shape:
                            st["pc_exp_avg"] = torch.zeros_like(gW, device=gW.device, dtype=self.ema_dtype)
                        exp_avg = st["pc_exp_avg"]
                        exp_avg.mul_(self.ema_beta1).add_(gW.to(self.ema_dtype), alpha=(1.0 - self.ema_beta1))

                        if "pc_exp_counts" not in st or st["pc_exp_counts"].shape != counts.shape:
                            st["pc_exp_counts"] = torch.zeros_like(counts, device=dev, dtype=self.ema_dtype)
                        exp_counts = st["pc_exp_counts"]
                        exp_counts.mul_(self.ema_beta2).add_(counts.to(self.ema_dtype), alpha=(1.0 - self.ema_beta2))

                        m_hat = self._bias_correct(exp_avg, self.ema_beta1, step_i).to(gW.dtype)
                        c_hat = self._bias_correct(exp_counts, self.ema_beta2, step_i).to(gW.dtype)

                        inv_freq = (c_hat + self.damping).clamp_min(self.ema_eps).pow(-1.0)
                        scaler = torch.where(c_hat > 0, inv_freq, torch.ones_like(inv_freq))
                        gW.copy_(m_hat * scaler.unsqueeze(-1))
                    continue

                # Linear/Conv: right-precondition gradient
                if W.ndim < 2:
                    continue

                G = gW.to(dev)
                pre_before = torch.linalg.vector_norm(G).item()
                orig_shape = G.shape
                G_flat = G.view(G.shape[0], -1)

                G_flat = self._apply_right_precond(G_flat, X, W, dev, update_ema=True)

                Gp = G_flat.view(orig_shape)
                pre_after = torch.linalg.vector_norm(Gp).item()
                logs['total_grad_norm'] += pre_before
                logs['total_precond_norm'] += pre_after

                W.grad.copy_(Gp.to(W.grad.device))

        # ============ POST-STEP: Update EMA stats only (don't touch grads) ============
        elif self.precond_mode == 'post':
            # Just update EMA statistics from activations, but don't modify gradients
            for m in self._hooks.layers:
                W = getattr(m, 'weight', None)
                X = getattr(m, '_pc_x', None)
                if W is None or X is None:
                    continue
                if isinstance(m, nn.Embedding) or W.ndim < 2:
                    continue

                dev = self.device_override or W.device
                Xd = X.to(dev)
                N = max(1, Xd.shape[0])

                # Update EMA stats (but don't apply to anything yet)
                if self.use_ema:
                    step_i = self._get_ema_step(W)
                    st = self._pc_state.setdefault(W, {})
                    mode = 'diag' if self.approx_diag else self.approx_mode

                    mu_b = Xd.mean(dim=0)
                    diagE2_b = (Xd * Xd).mean(dim=0)

                    if mode in ('diag', 'rank1'):
                        mu_b2 = mu_b.to(self.ema_dtype)
                        m2_b2 = diagE2_b.to(self.ema_dtype)
                        if "pc_exp_mu" not in st or st["pc_exp_mu"].shape != mu_b2.shape:
                            st["pc_exp_mu"] = torch.zeros_like(mu_b2, device=dev, dtype=self.ema_dtype)
                            st["pc_exp_m2"] = torch.zeros_like(m2_b2, device=dev, dtype=self.ema_dtype)
                        st["pc_exp_mu"].mul_(self.ema_beta2).add_(mu_b2, alpha=(1.0 - self.ema_beta2))
                        st["pc_exp_m2"].mul_(self.ema_beta2).add_(m2_b2, alpha=(1.0 - self.ema_beta2))
                    else:
                        Xw = Xd.to(self.ema_dtype)
                        Sin_b = _symmetrize((Xw.t() @ Xw) / float(N))
                        if "pc_exp_Sin" not in st or st["pc_exp_Sin"].shape != Sin_b.shape:
                            st["pc_exp_Sin"] = torch.zeros_like(Sin_b, device=dev, dtype=self.ema_dtype)
                        st["pc_exp_Sin"].mul_(self.ema_beta2).add_(Sin_b, alpha=(1.0 - self.ema_beta2))

        # ============ DECOUPLED WEIGHT DECAY (same for both modes) ============
        if self.weight_decay > 0.0:
            for group in self.base_optimizer.param_groups:
                lr = group.get('lr', 1.0)
                for p in group['params']:
                    if p.grad is None:
                        continue
                    if (not self.decay_bias) and (p.ndim < 2):
                        continue
                    p.add_(p, alpha=-lr * self.weight_decay)

        # ============ BASE OPTIMIZER STEP ============
        self.base_optimizer.step()

        # ============ POST-STEP PRECONDITIONING ============
        if self.precond_mode == 'post':
            for m in self._hooks.layers:
                W = getattr(m, 'weight', None)
                X = getattr(m, '_pc_x', None)
                if W is None or X is None or W not in before:
                    continue
                if isinstance(m, nn.Embedding) or W.ndim < 2:
                    continue

                dev = self.device_override or W.device
                W_before = before[W]

                # Compute the update that the base optimizer produced
                delta = (W.data - W_before).to(dev)
                delta_norm_before = torch.linalg.vector_norm(delta).item()

                if delta_norm_before < 1e-12:
                    continue  # No meaningful update

                orig_shape = delta.shape
                delta_flat = delta.view(delta.shape[0], -1)

                # Apply right-preconditioning to the update (not the gradient!)
                # Don't update EMA again - we already did that above
                delta_precond = self._apply_right_precond(delta_flat, X, W, dev, update_ema=False)
                delta_precond = delta_precond.view(orig_shape)

                delta_norm_after = torch.linalg.vector_norm(delta_precond).item()

                # Optional: normalize to preserve step scale
                if self.normalize_update and delta_norm_after > 1e-12:
                    delta_precond = delta_precond * (delta_norm_before / delta_norm_after)
                    delta_norm_after = delta_norm_before

                # Optional: blend with original update
                if self.blend_lambda < 1.0:
                    delta_final = (1.0 - self.blend_lambda) * delta + self.blend_lambda * delta_precond
                else:
                    delta_final = delta_precond

                # Apply the preconditioned update
                W.data.copy_((W_before + delta_final).to(W.device))

                # Diagnostics
                if self.log_diagnostics:
                    cos_sim = (delta.view(-1) @ delta_precond.view(-1)) / (
                        torch.linalg.vector_norm(delta.view(-1)) *
                        torch.linalg.vector_norm(delta_precond.view(-1)) + 1e-12
                    )
                    logs['cosine_sim'] += cos_sim.item()
                    logs['rms_ratio'] += (delta_norm_after / max(delta_norm_before, 1e-12))
                    logs['n_layers'] += 1

                logs['total_grad_norm'] += delta_norm_before
                logs['total_precond_norm'] += delta_norm_after

        # ============ COMPUTE TOTAL UPDATE NORM ============
        upd = 0.0
        for p, pre in before.items():
            upd += torch.linalg.vector_norm(p.data - pre).detach().cpu().item()
        logs['update_norm'] = upd

        # Average diagnostics over layers
        if logs['n_layers'] > 0:
            logs['cosine_sim'] /= logs['n_layers']
            logs['rms_ratio'] /= logs['n_layers']

        self._last_log = logs
        return loss

    def zero_grad(self, set_to_none=True):
        return self.base_optimizer.zero_grad(set_to_none=set_to_none)

    def pop_last_log(self) -> Optional[Dict]:
        out, self._last_log = self._last_log, None
        return out

    def close(self):
        self._hooks.close()

    def state_dict(self):
        sd = self.base_optimizer.state_dict()
        sd["pc_state"] = self._pc_state
        return sd

    def load_state_dict(self, state_dict):
        self._pc_state = state_dict.pop("pc_state", {})
        self.base_optimizer.load_state_dict(state_dict)


# -------------------------
# EMA helper (model weights EMA; kept)
# -------------------------
class ModelEMA:
    """
    Keeps an exponential moving average of selected trainable params.
    - Call .update(model) after each optimizer.step()
    - Use `with ema.apply_to(model):` to swap in EMA weights for evaluation.
    """
    def __init__(self, model: nn.Module, decay: float = 0.999,
                 exclude_bias_norm: bool = True, device: Optional[torch.device] = None):
        self.decay = float(decay)
        self.exclude_bias_norm = bool(exclude_bias_norm)
        self.device = device
        self.params, self.names = [], []
        for n, p in model.named_parameters():
            if not p.requires_grad: continue
            if self.exclude_bias_norm:
                if n.endswith(".bias"): continue
                if any(k in n.lower() for k in (".bn", ".ln", ".norm", "layer_norm", "layernorm")) and n.endswith(".weight"):
                    continue
            self.params.append(p)
            self.names.append(n)
        self.shadow = [p.detach().clone().to(device or p.device) for p in self.params]
        for t in self.shadow: t.requires_grad_(False)
        self._backup: Dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def update(self, model: nn.Module):
        d = self.decay
        for p, s in zip(self.params, self.shadow):
            pd = p.detach()
            if s.device != pd.device: s.data = s.data.to(pd.device)
            s.mul_(d).add_(pd, alpha=1.0 - d)

    @contextlib.contextmanager
    def apply_to(self, model: nn.Module):
        try:
            self._backup = {n: dict(model.named_parameters())[n].detach().clone() for n in self.names}
            with torch.no_grad():
                named = dict(model.named_parameters())
                for n, s in zip(self.names, self.shadow):
                    named[n].data.copy_(s.data.to(named[n].device, dtype=named[n].dtype))
            yield
        finally:
            with torch.no_grad():
                named = dict(model.named_parameters())
                for n, w in self._backup.items():
                    named[n].data.copy_(w.data.to(named[n].device, dtype=named[n].dtype))
            self._backup = {}

    def to(self, device):
        self.shadow = [t.to(device) for t in self.shadow]
        self.device = device
        return self


# -------------------------
# Optimizer builders
# -------------------------
@dataclass
class TrainCfg:
    name: str
    opt: str                   # 'adamw' | 'muon' | 'sgd' | 'signum' | 'splus' | 'adamuon'
    lr: float = 1e-3
    wd: float = 0.0
    momentum: float = 0.9
    nesterov: bool = True

    # AdamW-specific: EMA betas
    # When using preconditioner EMA, these will be auto-scaled to achieve desired_beta
    adam_betas: tuple = (0.9, 0.999)  # (beta1, beta2) for AdamW

    # muon
    muon_hidden_lr: float = 0.02
    muon_aux_lr: float = 3e-4
    muon_aux_betas: tuple = (0.9, 0.95)
    muon_wd: float = 0.01

    # adamuon
    adamuon_momentum: float = 0.95
    adamuon_ns_steps: int = 5
    adamuon_eps: float = 1e-8

    # right-precond
    use_right: bool = False
    use_scheduler: bool = True
    sched_eta_min: float = 0.0
    sched_warmup_frac: float = 0.05
    pc_damping: float = 1e-4
    pc_diag: bool = False
    pc_mode: str = 'cholesky'  # 'cholesky' | 'diag' | 'rank1' | 'rankk'
    pc_rank_k: int = 8
    pc_jitter_scale: float = 1e-4
    pc_max_backoff: int = 3
    pc_exclude_names: tuple = ()
    decay_bias: bool = False

    # EMA-inside-preconditioner
    pc_use_ema: bool = False
    pc_ema_betas: tuple = (0.95, 0.95)  # (beta1_precond, beta2_precond)
    pc_ema_bias_correction: bool = False
    pc_ema_eps: float = 1e-12

    # EMA scaling for AdamW+Preconditioner
    # When True, automatically scales AdamW betas based on:
    # (1 - β_precond)(1 - β_adam) = (1 - β_desired)
    # This ensures the effective EMA rate matches desired_adam_betas
    adam_scale_ema_for_precond: bool = False
    desired_adam_betas: tuple = (0.95, 0.999)  # Desired effective betas when using precond EMA

    # Post-step preconditioning (more principled for SPlus)
    pc_apply_mode: str = 'pre'        # 'pre' (modify grad) | 'post' (modify update)
    pc_normalize_update: bool = True  # RMS-normalize preconditioned update
    pc_blend_lambda: float = 1.0      # blend: (1-λ)*U_base + λ*U_precond
    pc_log_diagnostics: bool = False  # log cosine sim, RMS ratio

    # EMA on weights (model EMA)
    use_ema: bool = True
    ema_decay: float = 0.99
    ema_update_every: int = 1
    ema_exclude_bias_norm: bool = True

    # signum specifics (optional)
    signum_decoupled_wd: bool = False  # can use as a knob if you want


def build_muon_param_groups(model: nn.Module, cfg: TrainCfg):
    body = list(model.body.parameters()) if hasattr(model, "body") else list(model.parameters())
    hidden_w = [p for p in body if p.ndim >= 2]
    hidden_gb = [p for p in body if p.ndim <  2]
    nonhidden = []
    if hasattr(model, "head"):  nonhidden += list(model.head.parameters())
    if hasattr(model, "embed"): nonhidden += list(model.embed.parameters())
    return [
        dict(params=hidden_w, use_muon=True,  lr=cfg.muon_hidden_lr, weight_decay=cfg.muon_wd),
        dict(params=hidden_gb + nonhidden, use_muon=False,
             lr=cfg.muon_aux_lr, betas=cfg.muon_aux_betas, weight_decay=cfg.muon_wd),
    ]


def _build_scheduler(optimizer: Optimizer, steps_per_epoch: int, epochs: int,
                     use_scheduler: bool = True, eta_min: float = 0.0, warmup_frac: float = 0.05):
    if not use_scheduler:
        return None
    total_steps = max(1, steps_per_epoch * epochs)
    warmup_steps = int(max(0.0, warmup_frac) * total_steps)
    if warmup_steps > 0:
        warmup = LambdaLR(optimizer, lr_lambda=lambda s: min(1.0, (s + 1) / max(1, warmup_steps)))
        cosine = CosineAnnealingLR(optimizer, T_max=max(1, total_steps - warmup_steps), eta_min=eta_min)
        return SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps])
    else:
        return CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=eta_min)


def _compute_scaled_adam_betas(
    desired_betas: Tuple[float, float],
    precond_betas: Tuple[float, float],
    scale_ema: bool
) -> Tuple[float, float]:
    """
    Compute scaled Adam betas to achieve desired effective EMA when using preconditioner EMA.

    For Cholesky preconditioning:
    - Preconditioner's beta2 EMA's the curvature matrix (exp_Sin)
    - This affects gradient transformation, which interacts with AdamW's beta1 (gradient momentum)
    - AdamW's beta2 (variance EMA) is independent, so we leave it unchanged

    Relationship for beta1: (1 - β_precond2)(1 - β_adam1) = (1 - β_desired1)
    Solving for β_adam1: β_adam1 = 1 - (1 - β_desired1)/(1 - β_precond2)

    Args:
        desired_betas: (beta1_desired, beta2_desired) - target effective EMA rates
        precond_betas: (beta1_precond, beta2_precond) - preconditioner EMA rates
        scale_ema: If False, return desired_betas unchanged

    Returns:
        (beta1_adam, beta2_adam) - scaled betas for AdamW
    """
    if not scale_ema:
        return desired_betas

    beta1_desired, beta2_desired = desired_betas
    beta1_precond, beta2_precond = precond_betas

    # Only scale beta1: preconditioner's curvature EMA (beta2_precond) interacts with AdamW's gradient momentum (beta1_adam)
    # β_adam1 = 1 - (1 - β_desired1)/(1 - β_precond2)
    beta1_adam = 1.0 - (1.0 - beta1_desired) / (1.0 - beta2_precond)

    # Leave beta2 unchanged at desired value (no interaction with preconditioner)
    beta2_adam = beta2_desired

    # Clamp beta1 to valid range [0, 1)
    beta1_adam = max(0.0, min(0.9999, beta1_adam))

    return (beta1_adam, beta2_adam)


def build_optimizer(model: nn.Module, cfg: TrainCfg):
    # Determine Adam betas (with optional EMA scaling for preconditioner)
    adam_betas = getattr(cfg, 'adam_betas', (0.9, 0.999))

    # If using preconditioner EMA with AdamW, optionally scale the betas
    if cfg.opt == 'adamw' and cfg.use_right and getattr(cfg, 'pc_use_ema', False):
        scale_ema = getattr(cfg, 'adam_scale_ema_for_precond', False)
        if scale_ema:
            desired_betas = getattr(cfg, 'desired_adam_betas', (0.95, 0.999))
            precond_betas = getattr(cfg, 'pc_ema_betas', (0.95, 0.95))
            adam_betas = _compute_scaled_adam_betas(desired_betas, precond_betas, scale_ema)
            print(f"[AdamW+Precond] Scaling Adam beta1 for preconditioner curvature EMA:")
            print(f"  Desired effective betas (beta1, beta2): {desired_betas}")
            print(f"  Preconditioner EMA betas (unused, curvature): {precond_betas}")
            print(f"  Scaled Adam betas (beta1 scaled, beta2 unchanged): {adam_betas}")

    # Base optimizer
    if cfg.opt == 'adamw':
        base = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.0, betas=adam_betas)

    elif cfg.opt == 'muon':
        assert MUON_AVAILABLE, "Muon requested but not available."
        base = SingleDeviceMuonWithAuxAdam(build_muon_param_groups(model, cfg))

    elif cfg.opt in ('signum', 'sigplus'):
        # "sigplus" is treated as an alias of Signum to match your request wording.
        # If you want sigplus to differ, wire it here (e.g., decoupled WD on by default).
        base = Signum(
            model.parameters(),
            lr=cfg.lr,
            momentum=cfg.momentum,
            weight_decay=0.0,
            decoupled_weight_decay=bool(getattr(cfg, "signum_decoupled_wd", False)),
        )

    elif cfg.opt == 'adamuon':
        # AdaMuon returns two optimizers: AdamW for embed/head/1D, AdaMuon for 2D
        adamw_opt, adamuon_opt = configure_adamuon_optimizers(
            model,
            lr=cfg.lr,
            weight_decay=cfg.wd,
            momentum=getattr(cfg, 'adamuon_momentum', 0.95),
            ns_steps=getattr(cfg, 'adamuon_ns_steps', 5),
            eps=getattr(cfg, 'adamuon_eps', 1e-8),
            exclude_embed_head=True,
        )

        # If using right preconditioning, wrap AdaMuon optimizer
        if cfg.use_right:
            approx_mode = getattr(cfg, "pc_mode", "cholesky")
            if cfg.pc_diag:
                approx_mode = 'diag'

            # Wrap only the AdaMuon optimizer (handles 2D params)
            # AdamW handles embed/head/1D and doesn't need preconditioning
            wrapped_adamuon = RightPrecondWrapper(
                model,
                adamuon_opt,
                damping=cfg.pc_damping,
                damping_mode='trace',
                jitter_scale=getattr(cfg, "pc_jitter_scale", 1e-4),
                max_backoff=getattr(cfg, "pc_max_backoff", 3),
                approx_diag=cfg.pc_diag,
                approx_mode=approx_mode,
                rank_k=cfg.pc_rank_k,
                weight_decay=0.0,  # AdaMuon already handles WD internally
                decay_bias=cfg.decay_bias,
                device=DEVICE,
                exclude_names=list(getattr(cfg, "pc_exclude_names", ())) + ['embed', 'wte', 'lm_head', 'head'],
                use_ema=bool(getattr(cfg, "pc_use_ema", False)),
                ema_betas=tuple(getattr(cfg, "pc_ema_betas", (0.95, 0.95))),
                ema_bias_correction=bool(getattr(cfg, "pc_ema_bias_correction", True)),
                ema_dtype=torch.float32,
                ema_eps=float(getattr(cfg, "pc_ema_eps", 1e-12)),
                # Post-step preconditioning options
                precond_mode=str(getattr(cfg, "pc_apply_mode", "pre")),
                normalize_update=bool(getattr(cfg, "pc_normalize_update", True)),
                blend_lambda=float(getattr(cfg, "pc_blend_lambda", 1.0)),
                log_diagnostics=bool(getattr(cfg, "pc_log_diagnostics", False)),
            )
            print(f"[AdaMuon] Wrapped with RightPrecondWrapper (damping={cfg.pc_damping}, mode={approx_mode})")
            return (adamw_opt, wrapped_adamuon), 'adamuon'
        else:
            # No right preconditioning
            return (adamw_opt, adamuon_opt), 'adamuon'

    else:
        raise ValueError(cfg.opt)

    # Wrap with right preconditioner (for non-adamuon optimizers)
    if cfg.use_right:
        approx_mode = getattr(cfg, "pc_mode", "cholesky")
        if cfg.pc_diag:
            approx_mode = 'diag'

        wrap = RightPrecondWrapper(
            model,
            base,
            damping=cfg.pc_damping,
            damping_mode='trace',
            jitter_scale=getattr(cfg, "pc_jitter_scale", 1e-4),
            max_backoff=getattr(cfg, "pc_max_backoff", 3),
            approx_diag=cfg.pc_diag,
            approx_mode=approx_mode,
            rank_k=cfg.pc_rank_k,
            weight_decay=cfg.wd,
            decay_bias=cfg.decay_bias,
            device=DEVICE,
            exclude_names=list(getattr(cfg, "pc_exclude_names", ())),
            use_ema=bool(getattr(cfg, "pc_use_ema", False)),
            ema_betas=tuple(getattr(cfg, "pc_ema_betas", (0.95, 0.95))),
            ema_bias_correction=bool(getattr(cfg, "pc_ema_bias_correction", True)),
            ema_dtype=torch.float32,
            ema_eps=float(getattr(cfg, "pc_ema_eps", 1e-12)),
            # Post-step preconditioning options
            precond_mode=str(getattr(cfg, "pc_apply_mode", "pre")),
            normalize_update=bool(getattr(cfg, "pc_normalize_update", True)),
            blend_lambda=float(getattr(cfg, "pc_blend_lambda", 1.0)),
            log_diagnostics=bool(getattr(cfg, "pc_log_diagnostics", False)),
        )
        return wrap, wrap

    # If not using wrapper, allow optimizer-native WD for adamw only
    if cfg.opt == 'adamw' and cfg.wd > 0:
        base = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd, betas=adam_betas)

    # For signum without wrapper: WD is handled internally if needed
    return base, None


# -------------------------
# Training (BC) with stability logging + EMA + Validation
# -------------------------
def _cat_param_vector(params) -> torch.Tensor:
    vecs = [p.detach().view(-1) for p in params if p.requires_grad]
    return torch.cat(vecs) if len(vecs) else torch.tensor(0.0)

def train_bc(model: nn.Module,
             loader: DataLoader,
             cfg: TrainCfg,
             epochs=500,
             device=DEVICE,
             val_loader: Optional[DataLoader] = None,
             log_lr: bool = True):
    """
    Trains for `epochs`, returns:
      dict(losses=[...], val_losses=[...], logs=..., ema=ema, lrs=[...] (optional)
    """
    model.to(device).train()
    criterion = nn.MSELoss()
    build_result = build_optimizer(model, cfg)

    # Handle dual optimizer case (adamuon returns two optimizers)
    is_adamuon = False
    adamw_opt = None
    adamuon_opt = None
    opt = None
    wrapper = None

    if isinstance(build_result[1], str) and build_result[1] == 'adamuon':
        is_adamuon = True
        adamw_opt, adamuon_opt = build_result[0]
        # Use adamw_opt as the primary for scheduler (it handles embed/head/1D)
        opt = adamw_opt if adamw_opt is not None else adamuon_opt
        # Check if adamuon_opt is wrapped with RightPrecondWrapper
        if isinstance(adamuon_opt, RightPrecondWrapper):
            wrapper = adamuon_opt
        else:
            wrapper = None
    else:
        opt, wrapper = build_result

    use_sched = bool(getattr(cfg, "use_scheduler", True))

    steps_per_epoch = max(1, len(loader))
    scheduler = _build_scheduler(
        opt, steps_per_epoch, epochs,
        use_scheduler=use_sched,
        eta_min=getattr(cfg, "sched_eta_min", 0.0),
        warmup_frac=getattr(cfg, "sched_warmup_frac", 0.05),
    )

    # Model EMA
    ema = None
    if cfg.use_ema:
        ema = ModelEMA(model, decay=cfg.ema_decay,
                       exclude_bias_norm=cfg.ema_exclude_bias_norm).to(device)

    train_losses, val_losses, lrs = [], [], []
    logs = dict(total_grad_norm=[], total_precond_norm=[], update_norm=[], epoch_time_s=[])
    step_i = 0

    for _ in tqdm(range(epochs), desc=f"Train [{cfg.name}]"):
        epoch_start = time.perf_counter()
        model.train()
        epoch_loss = 0.0
        for obs, acts in loader:
            obs  = obs.to(device, non_blocking=True)
            acts = acts.to(device, non_blocking=True).view(obs.size(0), -1)

            # Zero gradients
            if is_adamuon:
                if adamw_opt is not None:
                    adamw_opt.zero_grad(set_to_none=True)
                if adamuon_opt is not None:
                    adamuon_opt.zero_grad(set_to_none=True)
            elif hasattr(opt, 'zero_grad'):
                opt.zero_grad(set_to_none=True)

            pred = model(obs)
            loss = criterion(pred, acts)
            loss.backward()

            before = _cat_param_vector(model.parameters())

            # Step optimizer(s)
            if is_adamuon:
                if adamw_opt is not None:
                    adamw_opt.step()
                if adamuon_opt is not None:
                    adamuon_opt.step()
            else:
                opt.step()

            if scheduler is not None:
                scheduler.step()

            # EMA update
            step_i += 1
            if ema is not None and (step_i % max(1, cfg.ema_update_every) == 0):
                ema.update(model)

            # Stats
            if wrapper is None:
                gsum = 0.0
                for p in model.parameters():
                    if p.grad is not None:
                        gsum += torch.linalg.vector_norm(p.grad).detach().cpu().item()
                pre = np.nan
            else:
                L = wrapper.pop_last_log() or {}
                gsum = L.get('total_grad_norm', np.nan)
                pre  = L.get('total_precond_norm', np.nan)

            after = _cat_param_vector(model.parameters())
            upd = torch.linalg.vector_norm(after - before).detach().cpu().item()

            logs['total_grad_norm'].append(gsum)
            logs['total_precond_norm'].append(pre)
            logs['update_norm'].append(upd)

            epoch_loss += loss.item() * obs.size(0)

        mean_train = epoch_loss / len(loader.dataset)
        train_losses.append(mean_train)

        # Validation loss on expert trajectories
        with torch.no_grad():
            model.eval()
            use_loader = val_loader if val_loader is not None else loader
            tot, denom = 0.0, 0
            for obs, acts in use_loader:
                obs  = obs.to(device, non_blocking=True)
                acts = acts.to(device, non_blocking=True).view(obs.size(0), -1)
                out = model(obs)
                tot += criterion(out, acts).item() * obs.size(0)
                denom += obs.size(0)
            val_losses.append(tot / max(1, denom))

        if log_lr:
            lrs.append(opt.param_groups[0]['lr'])
        logs['epoch_time_s'].append(time.perf_counter() - epoch_start)

    if wrapper is not None:
        wrapper.close()

    model.eval()
    return dict(losses=train_losses, val_losses=val_losses, logs=logs, ema=ema, lrs=lrs)


# -------------------------
# Eval utils
# -------------------------
EPS = 1e-9

def _forward_fill_right(cur: np.ndarray) -> np.ndarray:
    out = cur.copy()
    N, T = out.shape
    for i in range(N):
        row = out[i]
        finite = np.isfinite(row)
        if finite.any():
            last = np.where(finite)[0][-1]
            if last < T-1: out[i, last+1:] = row[last]
    return out

def compute_expert_curves(env_name, expert_path, max_timesteps, seeds):
    seeds = np.asarray(seeds, dtype=np.uint32)
    probe = rollout_expert(env_name, expert_path, max_timesteps, seed=int(seeds[0]))
    T = probe['acts'].shape[0]
    cur = np.full((len(seeds), T), np.nan, dtype=np.float64)
    for i, s in enumerate(tqdm(seeds, desc="Expert rollouts", leave=False)):
        ex = rollout_expert(env_name, expert_path, max_timesteps, seed=int(s))
        L = min(len(ex['rewards']), T)
        if L > 0: cur[i, :L] = np.cumsum(ex['rewards'][:L])
    return _forward_fill_right(cur)

def compute_method_curves(env_name, expert_path, model, max_timesteps, seeds, chunk_len=1, ema=None):
    seeds = np.asarray(seeds, dtype=np.uint32)
    model = model.cpu().eval()
    probe = rollout_expert(env_name, expert_path, max_timesteps, seed=int(seeds[0]))
    T = probe['acts'].shape[0]
    cur = np.full((len(seeds), T), np.nan, dtype=np.float64)

    ctx = ema.apply_to(model) if ema is not None else contextlib.nullcontext()
    with ctx:
        with torch.no_grad():
            for i, s in enumerate(tqdm(seeds, desc="Learner rollouts", leave=False)):
                le = rollout_learned(env_name, model, max_timesteps, seed=int(s), chunk_len=chunk_len)
                L = min(len(le['rewards']), T)
                if L > 0: cur[i, :L] = np.cumsum(le['rewards'][:L])
    return _forward_fill_right(cur)

def timewise_q10_q50_q90(arr):
    med = np.percentile(arr, 50, axis=0)
    p10 = np.percentile(arr, 10, axis=0)
    p90 = np.percentile(arr, 90, axis=0)
    return med, p10, p90

def _tile_expert_to_match(expert_cur: np.ndarray, learner_cur: np.ndarray) -> np.ndarray:
    Ne, T = expert_cur.shape
    Nl, Tl = learner_cur.shape
    assert T == Tl, f"time dims differ: expert {T} vs learner {Tl}"
    if Nl == Ne: return expert_cur
    if Nl % Ne == 0: return np.tile(expert_cur, (Nl // Ne, 1))
    if Ne == 1: return np.repeat(expert_cur, Nl, axis=0)
    raise ValueError(f"Cannot pair-normalize: learner rows {Nl} not a multiple of expert rows {Ne}.")

def paired_normalized_curves(expert_cur, learner_cur):
    expert_matched = _tile_expert_to_match(expert_cur, learner_cur)
    denom = np.maximum(expert_matched, EPS)
    norm  = learner_cur / denom
    return timewise_q10_q50_q90(norm)

def final_norm_stats(expert_cur: np.ndarray, learner_cur: np.ndarray) -> Dict[str, float]:
    expert_matched = _tile_expert_to_match(expert_cur, learner_cur)
    final_ex = expert_matched[:, -1]
    final_le = learner_cur[:, -1]
    fn = final_le / np.maximum(final_ex, EPS)
    return {
        "median": float(np.median(fn)),
        "mean":   float(np.mean(fn)),
        "p10":    float(np.percentile(fn, 10)),
        "p90":    float(np.percentile(fn, 90)),
        "_raw":   fn,   # per-trajectory normalized rewards, used for bootstrap
    }


def bootstrap_reward_stats(
    raw_rewards: np.ndarray,
    n_bootstrap: int = 2000,
    sample_size: int = None,
    quantiles: tuple = (0.10, 0.50, 0.90),
    seed: int = 42,
) -> Dict[str, float]:
    """Bootstrap the normalized reward distribution.

    Pools all per-trajectory normalized rewards (across all data seeds and eval
    seeds), then draws `n_bootstrap` samples of size `sample_size` without
    replacement and computes the 10th, 50th, and 90th quantiles of bootstrap medians.

    Args:
        raw_rewards: 1-D array of per-trajectory normalized rewards (pooled across seeds).
        n_bootstrap: Number of bootstrap draws.
        sample_size: Trajectories per draw. Defaults to min(100, len(raw_rewards)).
        quantiles: Quantiles to report (default: 10th, 50th, 90th).
        seed: RNG seed for reproducibility.

    Returns:
        Dict with keys boot_p10, boot_p50, boot_p90, boot_mean, boot_std, n_pooled.
    """
    raw_rewards = np.asarray(raw_rewards, dtype=np.float64)
    raw_rewards = raw_rewards[np.isfinite(raw_rewards)]
    n = len(raw_rewards)
    if sample_size is None:
        sample_size = min(100, n)
    assert n >= sample_size, f"Need at least {sample_size} rewards, got {n}"
    rng = np.random.default_rng(seed)
    boot_medians = np.array([
        np.median(raw_rewards[rng.choice(n, size=sample_size, replace=False)])
        for _ in range(n_bootstrap)
    ])
    return {
        "boot_p10":  float(np.quantile(boot_medians, quantiles[0])),
        "boot_p50":  float(np.quantile(boot_medians, quantiles[1])),
        "boot_p90":  float(np.quantile(boot_medians, quantiles[2])),
        "boot_mean": float(boot_medians.mean()),
        "boot_std":  float(boot_medians.std()),
        "n_pooled":  int(n),
    }


# -------------------------
# Plot & Save helpers
# -------------------------
FIG_DIR = "figs"
def set_fig_dir(root: str):
    global FIG_DIR
    FIG_DIR = os.path.join(root, "figs")
    os.makedirs(FIG_DIR, exist_ok=True)

def savefig(fname: str):
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, fname)
    plt.savefig(path, dpi=200, bbox_inches='tight')
    print(f"[saved] {path}")

def smooth(y, k=31):
    y = np.asarray(y, dtype=float)
    if len(y) < k: return y
    w = np.ones(k)/k
    return np.convolve(y, w, mode='same')


# -------------------------
# Validation loader
# -------------------------
def build_val_loader(env_name: str,
                     expert_path: str,
                     max_T: int,
                     num_traj: int,
                     seed: int,
                     batch_size: int,
                     device: torch.device = DEVICE) -> DataLoader:
    trajs_val = CollectTrajs(
        env_name=env_name,
        policy_path=expert_path,
        max_timesteps=max_T,
        num_trajectories=int(num_traj),
        noise_scale=0.0,
        prop_noised=0.0,
        deterministic=True,
        seed=int(seed)
    )
    return TrajLoader(trajs_val, chunk_len=1, batch_size=batch_size, device=str(device))


# -------------------------
# Autotuner (modest grid)
# -------------------------
@dataclass
class TuneCfg:
    method: str               # e.g. 'AdamW' | 'SGD' | 'Muon' | 'Signum' | 'SPlus' | 'DoPe+Signum' ...
    base_opt: str             # 'adamw' | 'sgd' | 'muon' | 'signum' | 'sigplus' | 'splus'
    use_right: bool
    grid: List[Dict]          # list of hyperparam dicts

def grid(**kwargs):
    keys = list(kwargs.keys())
    vals = [v if isinstance(v, (list, tuple)) else [v] for v in kwargs.values()]
    return [dict(zip(keys, combo)) for combo in product(*vals)]

def run_once(env_name, expert_path, od, ad, make_model_fn, data_seed, train_cfg: TrainCfg,
             epochs, max_T, eval_seeds, num_traj, batch_size, device=DEVICE):
    trajs = CollectTrajs(env_name=env_name, policy_path=expert_path, max_timesteps=max_T,
                         num_trajectories=int(num_traj), noise_scale=0.0, prop_noised=0.0,
                         deterministic=True, seed=int(data_seed))
    loader = TrajLoader(trajs, chunk_len=1, batch_size=batch_size, device=str(device))

    val_loader = build_val_loader(env_name, expert_path, max_T, num_traj=min(5, max(1, num_traj//3)),
                                  seed=int(data_seed)+999, batch_size=batch_size, device=device)

    model = make_model_fn().to(device)
    out   = train_bc(model, loader, train_cfg, epochs=epochs, device=device, val_loader=val_loader)
    ema = out.get("ema", None)
    curves = compute_method_curves(env_name, expert_path, model, max_T, eval_seeds, chunk_len=1, ema=ema)
    return model.cpu().eval(), out, curves

def autotune(env_name, expert_path, od, ad, make_model_fn, tuner: TuneCfg,
             tune_seed, epochs, max_T, eval_seeds, num_traj, batch_size, device=DEVICE):
    best = None
    best_stats = None
    best_hp = None
    rows = []
    expert_curves_tune = compute_expert_curves(env_name, expert_path, max_T, eval_seeds)

    for hp in tqdm(tuner.grid, desc=f"Autotune [{tuner.method}]"):
        cfg = TrainCfg(
            name=f"{tuner.method}__tune",
            opt=tuner.base_opt,
            lr=hp.get('lr', 1e-3),
            wd=hp.get('wd', 0.0),
            momentum=hp.get('momentum', 0.9),
            nesterov=hp.get('nesterov', True),
            muon_hidden_lr=hp.get('muon_hidden_lr', 0.02),
            muon_aux_lr=hp.get('muon_aux_lr', 3e-4),
            muon_aux_betas=tuple(hp.get('muon_aux_betas', (0.9,0.95))),
            muon_wd=hp.get('muon_wd', 0.01),
            use_right=tuner.use_right,
            pc_damping=hp.get('pc_damping', 1e-4),
            pc_diag=hp.get('pc_diag', False),
            pc_mode=hp.get('pc_mode', 'cholesky'),
            pc_rank_k=hp.get('pc_rank_k', 8),
            pc_jitter_scale=hp.get('pc_jitter_scale', 1e-4),
            pc_max_backoff=hp.get('pc_max_backoff', 3),
            pc_use_ema=hp.get('pc_use_ema', False),
            pc_ema_betas=tuple(hp.get('pc_ema_betas', (0.95,0.95))),
            pc_ema_bias_correction=hp.get('pc_ema_bias_correction', False),
            pc_ema_eps=hp.get('pc_ema_eps', 1e-12),
            decay_bias=hp.get('decay_bias', False),
            signum_decoupled_wd=hp.get('signum_decoupled_wd', False),
            # Post-step preconditioning
            pc_apply_mode=hp.get('pc_apply_mode', 'pre'),
            pc_normalize_update=hp.get('pc_normalize_update', True),
            pc_blend_lambda=hp.get('pc_blend_lambda', 1.0),
            pc_log_diagnostics=hp.get('pc_log_diagnostics', False),
            # AdaMuon parameters
            adamuon_momentum=hp.get('adamuon_momentum', 0.95),
            adamuon_ns_steps=hp.get('adamuon_ns_steps', 5),
            adamuon_eps=hp.get('adamuon_eps', 1e-8),
            # Scheduler (AdaMuon typically uses constant LR)
            use_scheduler=hp.get('use_scheduler', True),
            use_ema=True, ema_decay=0.99, ema_update_every=1, ema_exclude_bias_norm=True,
        )

        def make_model_fn_inner():
            return ResidualMLP([od, 512, 512, 512], ad, activation=nn.GELU, use_layernorm=True)

        model, out, curves = run_once(env_name, expert_path, od, ad, make_model_fn_inner,
                                      tune_seed, cfg, epochs, max_T, eval_seeds,
                                      num_traj=num_traj, batch_size=batch_size, device=device)
        stats = final_norm_stats(expert_curves_tune, curves)
        rows.append(dict(hp=hp, **stats))

        if (best is None) or (stats['median'] > best_stats['median'] + 1e-12) or \
           (abs(stats['median'] - best_stats['median']) < 1e-12 and stats['mean'] > best_stats['mean']):
            best = dict(cfg=cfg, losses=out['losses'], curves=curves, ema=out.get("ema"))
            best_stats = stats
            best_hp = hp

    return best['cfg'], best['losses'], best['curves'], rows, best_hp


# -------------------------
# Reload tuned HPs
# -------------------------
def _best_json_path(out_dir: str) -> str:
    return os.path.join(out_dir, "best_hparams.json")

def maybe_reload_tuned(out_dir: str) -> Optional[Dict[str, Dict]]:
    path = _best_json_path(out_dir)
    if not os.path.isfile(path):
        return None
    with open(path, "r") as f:
        data = json.load(f)
    tuned_settings = {}
    for k,v in data.items():
        if k in ("timestamp","env","num_traj"): continue
        tuned_settings[k] = {'hp': v.get('hparams', {})}
    return tuned_settings

def cfg_from_hp(method_name: str, hp: Dict, base_opt: str, use_right: bool, od: int, ad: int) -> TrainCfg:
    return TrainCfg(
        name=f"{method_name}__reloaded",
        opt=base_opt,
        lr=hp.get('lr', 1e-3),
        wd=hp.get('wd', 0.0),
        momentum=hp.get('momentum', 0.9),
        nesterov=hp.get('nesterov', True),
        muon_hidden_lr=hp.get('muon_hidden_lr', 0.02),
        muon_aux_lr=hp.get('muon_aux_lr', 3e-4),
        muon_aux_betas=tuple(hp.get('muon_aux_betas', (0.9, 0.95))),
        muon_wd=hp.get('muon_wd', 0.01),
        use_right=use_right,
        pc_damping=hp.get('pc_damping', 1e-4),
        pc_diag=hp.get('pc_diag', False),
        pc_mode=hp.get('pc_mode', 'cholesky'),
        pc_rank_k=hp.get('pc_rank_k', 8),
        pc_jitter_scale=hp.get('pc_jitter_scale', 1e-4),
        pc_max_backoff=hp.get('pc_max_backoff', 3),
        pc_use_ema=hp.get('pc_use_ema', False),
        pc_ema_betas=tuple(hp.get('pc_ema_betas', (0.95,0.95))),
        pc_ema_bias_correction=hp.get('pc_ema_bias_correction', False),
        pc_ema_eps=hp.get('pc_ema_eps', 1e-12),
        decay_bias=hp.get('decay_bias', False),
        signum_decoupled_wd=hp.get('signum_decoupled_wd', False),
        # Post-step preconditioning
        pc_apply_mode=hp.get('pc_apply_mode', 'pre'),
        pc_normalize_update=hp.get('pc_normalize_update', True),
        pc_blend_lambda=hp.get('pc_blend_lambda', 1.0),
        pc_log_diagnostics=hp.get('pc_log_diagnostics', False),
        # AdaMuon parameters
        adamuon_momentum=hp.get('adamuon_momentum', 0.95),
        adamuon_ns_steps=hp.get('adamuon_ns_steps', 5),
        adamuon_eps=hp.get('adamuon_eps', 1e-8),
        # Scheduler (AdaMuon typically uses constant LR)
        use_scheduler=hp.get('use_scheduler', True),
        sched_eta_min=hp.get('sched_eta_min', 1e-5),
        sched_warmup_frac=hp.get('sched_warmup_frac', 0.05),
        use_ema=True, ema_decay=0.99, ema_update_every=1, ema_exclude_bias_norm=True,
    )

def override_lr(cfg: TrainCfg, new_lr: Optional[float]) -> TrainCfg:
    if new_lr is None:
        return cfg
    return replace(cfg, lr=float(new_lr))

def override_wd(cfg: TrainCfg, new_wd: Optional[float]) -> TrainCfg:
    if new_wd is None:
        return cfg
    return replace(cfg, wd=float(new_wd))

def override_damping(cfg: TrainCfg, new_damping: Optional[float]) -> TrainCfg:
    if new_damping is None:
        return cfg
    return replace(cfg, pc_damping=float(new_damping))

def override_opt(cfg: TrainCfg, new_opt: str) -> TrainCfg:
    return replace(cfg, opt=new_opt)

def override_pc_apply_mode(cfg: TrainCfg, mode: str) -> TrainCfg:
    return replace(cfg, pc_apply_mode=mode)

def _stack_sequences(seqs: List[Sequence[float]]) -> np.ndarray:
    if not seqs:
        return np.empty((0, 0), dtype=np.float64)
    max_len = max(len(s) for s in seqs)
    data = np.full((len(seqs), max_len), np.nan, dtype=np.float64)
    for i, s in enumerate(seqs):
        arr = np.asarray(s, dtype=np.float64)
        data[i, :len(arr)] = arr
    return data


# Method groups for cleaner plotting
METHOD_GROUPS = {
    "First-Order": ["AdamW", "SGD", "Signum", "DoPe+AdamW", "DoPe+SGD", "DoPe+Signum"],
    "Muon-Based": ["Muon", "AdaMuon", "DoPe+Muon", "DoPe+AdaMuon"],
    "Sign-Based": ["SPlus", "DoPe+SPlus"],
}

# Distinct colors for each base method (hue-based)
METHOD_BASE_COLORS = {
    "AdamW": np.array([31, 119, 180]) / 255,    # Blue
    "SGD": np.array([255, 127, 14]) / 255,      # Orange
    "Signum": np.array([44, 160, 44]) / 255,    # Green
    "Muon": np.array([214, 39, 40]) / 255,      # Red
    "AdaMuon": np.array([148, 103, 189]) / 255, # Purple
    "SPlus": np.array([140, 86, 75]) / 255,     # Brown
}


def _get_method_color(method: str) -> tuple:
    """Get color for a method. DoPe+ variants are lighter versions of base."""
    if method.startswith("DoPe+"):
        base = method[5:]  # Remove "DoPe+" prefix
        base_color = METHOD_BASE_COLORS.get(base, NEUTRAL_DARK_GREY)
        # Lighter, more saturated version for DoPe+
        return tuple(base_color * 0.7 + np.array([0.3, 0.3, 0.3]))
    else:
        return tuple(METHOD_BASE_COLORS.get(method, NEUTRAL_DARK_GREY))


def _get_method_style(method: str) -> dict:
    """Get line style for a method. Base=solid, DoPe+=dashed."""
    if method.startswith("DoPe+"):
        return {"linestyle": "--", "linewidth": 2.5}
    else:
        return {"linestyle": "-", "linewidth": 2.0}


def _get_method_colors(variants: List[str]) -> Dict[str, tuple]:
    """Assign colors to all variants."""
    return {v: _get_method_color(v) for v in variants}


def _save_plot_data_csv(filepath: str, per_run_rows: List[Dict[str, Any]],
                        aggregated_rows: List[Dict[str, float]]) -> None:
    """Save all plot data to CSV for reproducibility."""
    # Save aggregated summary
    agg_csv = filepath.replace(".csv", "_aggregated.csv")
    if aggregated_rows:
        fieldnames = list(aggregated_rows[0].keys())
        with open(agg_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in aggregated_rows:
                writer.writerow(row)
        print(f"[saved] {agg_csv}")

    # Training losses
    train_loss_csv = filepath.replace(".csv", "_train_losses.csv")
    with open(train_loss_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["variant", "seed", "epoch", "train_loss"])
        for row in per_run_rows:
            variant = row["variant"]
            seed = row.get("data_seed", 0)
            losses = row.get("train_losses", [])
            for epoch, loss in enumerate(losses):
                writer.writerow([variant, seed, epoch, loss])
    print(f"[saved] {train_loss_csv}")

    # Validation losses
    val_loss_csv = filepath.replace(".csv", "_val_losses.csv")
    with open(val_loss_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["variant", "seed", "epoch", "val_loss"])
        for row in per_run_rows:
            variant = row["variant"]
            seed = row.get("data_seed", 0)
            losses = row.get("val_losses", [])
            for epoch, loss in enumerate(losses):
                writer.writerow([variant, seed, epoch, loss])
    print(f"[saved] {val_loss_csv}")


def make_unified_plots(experiment_root: str,
                       per_run_rows: List[Dict[str, Any]],
                       aggregated_rows: List[Dict[str, float]]) -> None:
    variants = sorted({row["variant"] for row in per_run_rows})
    if not variants:
        return

    set_fig_dir(experiment_root)
    fig, axes = plt.subplots(3, 1, figsize=(12, 14))

    # Get consistent colors for variants
    colors = _get_method_colors(variants)

    # Train loss
    for variant in variants:
        runs = [row for row in per_run_rows if row["variant"] == variant]
        seqs = [row["train_losses"] for row in runs if row.get("train_losses")]
        stacked = _stack_sequences(seqs)
        if stacked.size == 0:
            continue
        mean = np.nanmean(stacked, axis=0)
        xs = np.arange(mean.shape[0])
        color = colors.get(variant, NEUTRAL_DARK_GREY)
        axes[0].plot(xs, mean, label=variant, color=color)
        if stacked.shape[0] > 1:
            lo = np.nanpercentile(stacked, 25, axis=0)
            hi = np.nanpercentile(stacked, 75, axis=0)
            axes[0].fill_between(xs, lo, hi, alpha=0.15, color=color)
    axes[0].set_title("Training Loss (MSE)", color=NEUTRAL_DARK_GREY)
    axes[0].set_xlabel("Epoch", color=NEUTRAL_DARK_GREY)
    axes[0].set_ylabel("Loss", color=NEUTRAL_DARK_GREY)
    axes[0].grid(True, alpha=0.2, color=NEUTRAL_MEDIUM_GREY)
    axes[0].legend(loc="upper right")
    axes[0].tick_params(colors=NEUTRAL_DARK_GREY)

    # Validation loss
    for variant in variants:
        runs = [row for row in per_run_rows if row["variant"] == variant]
        seqs = [row["val_losses"] for row in runs if row.get("val_losses")]
        stacked = _stack_sequences(seqs)
        if stacked.size == 0:
            continue
        mean = np.nanmean(stacked, axis=0)
        xs = np.arange(mean.shape[0])
        color = colors.get(variant, NEUTRAL_DARK_GREY)
        axes[1].plot(xs, mean, label=variant, color=color)
        if stacked.shape[0] > 1:
            lo = np.nanpercentile(stacked, 25, axis=0)
            hi = np.nanpercentile(stacked, 75, axis=0)
            axes[1].fill_between(xs, lo, hi, alpha=0.15, color=color)
    axes[1].set_title("Validation Loss (MSE)", color=NEUTRAL_DARK_GREY)
    axes[1].set_xlabel("Epoch", color=NEUTRAL_DARK_GREY)
    axes[1].set_ylabel("Loss", color=NEUTRAL_DARK_GREY)
    axes[1].grid(True, alpha=0.2, color=NEUTRAL_MEDIUM_GREY)
    axes[1].legend(loc="upper right")
    axes[1].tick_params(colors=NEUTRAL_DARK_GREY)

    # Reward & time bars
    agg_map = {row["variant"]: row for row in aggregated_rows}
    rewards = [agg_map.get(v, {}).get("reward_median", float("nan")) for v in variants]
    epoch_times = [agg_map.get(v, {}).get("mean_epoch_time_s", float("nan")) for v in variants]
    xs = np.arange(len(variants))
    width = 0.4
    bar_colors = [colors.get(v, NEUTRAL_DARK_GREY) for v in variants]
    axes[2].bar(xs - width / 2, rewards, width, color=bar_colors, label="Final reward (median)")
    ax2 = axes[2].twinx()
    ax2.bar(xs + width / 2, epoch_times, width, color=NEUTRAL_MEDIUM_GREY, alpha=0.6, label="Mean epoch time (s)")
    axes[2].set_xticks(xs)
    axes[2].set_xticklabels(variants, rotation=45, ha="right", color=NEUTRAL_DARK_GREY)
    axes[2].set_ylabel("Normalized final reward", color=NEUTRAL_DARK_GREY)
    ax2.set_ylabel("Epoch time (s)", color=NEUTRAL_MEDIUM_GREY)
    axes[2].set_title("Final Reward & Training Speed", color=NEUTRAL_DARK_GREY)
    axes[2].grid(True, axis="y", alpha=0.2, color=NEUTRAL_MEDIUM_GREY)
    axes[2].tick_params(colors=NEUTRAL_DARK_GREY)
    ax2.tick_params(colors=NEUTRAL_MEDIUM_GREY)

    handles1, labels1 = axes[2].get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    axes[2].legend(handles1 + handles2, labels1 + labels2, loc="upper left")

    fig.tight_layout()
    savefig("dfw_humanoid_unified.png")
    plt.close(fig)


def run_dfw_humanoid_experiment(args):
    set_seed_all(123)
    presets = build_presets()
    preset = presets['humanoid']
    env_name = args.env or preset['ENV_NAME']
    expert_path = args.expert or preset['EXPERT_PATH']
    out_root = args.out_root or preset['OUT_ROOT']
    experiment_root = os.path.join(out_root, "dfw_humanoid_exp")
    os.makedirs(experiment_root, exist_ok=True)

    NUM_TRAJ = 50
    data_seeds = [int(s) for s in args.data_seeds.split(",") if s.strip()]
    if not data_seeds:
        raise ValueError("No data seeds provided.")

    max_T = int(args.max_T)
    batch_size = int(args.batch_size)
    epochs = int(args.epochs_run)

    # Probe dims
    trajs_probe = CollectTrajs(env_name, expert_path, max_T, num_trajectories=5,
                               noise_scale=0.0, prop_noised=0.0, deterministic=True, seed=777)
    loader_probe = TrajLoader(trajs_probe, chunk_len=1, batch_size=4, device=str(DEVICE))
    x0, y0 = next(iter(loader_probe))
    od, ad = x0.shape[1], y0.shape[1]

    def make_model():
        return ResidualMLP([od, 512, 512, 512, 512], ad, activation=nn.GELU, use_layernorm=True)

    eval_rng = np.random.default_rng(4242)
    eval_seeds = eval_rng.integers(0, 2**32, size=50, dtype=np.uint32)
    expert_curves = compute_expert_curves(env_name, expert_path, max_T, eval_seeds)

    variant_specs: List[Tuple[str, TrainCfg]] = [
        ("adam", TrainCfg(
            name="adam",
            opt="adamw",
            lr=0.003,
            wd=0.01,
            use_right=False,
            use_scheduler=True,
            sched_eta_min=1e-5,
            sched_warmup_frac=0.05,
            ema_decay=0.99,
        )),
        ("muon", TrainCfg(
            name="muon",
            opt="muon",
            lr=0.001,
            wd=0.0,
            muon_hidden_lr=0.02,
            muon_aux_lr=3e-4,
            muon_aux_betas=(0.9, 0.95),
            muon_wd=0.005,
            use_right=False,
            use_scheduler=True,
            sched_eta_min=1e-5,
            sched_warmup_frac=0.05,
            ema_decay=0.99,
        )) if MUON_AVAILABLE else None,
        ("signum", TrainCfg(
            name="signum",
            opt="signum",
            lr=0.003,
            wd=0.0,
            momentum=0.9,
            use_right=False,
            use_scheduler=True,
            sched_eta_min=1e-5,
            sched_warmup_frac=0.05,
            ema_decay=0.99,
        )),
        ("splus", TrainCfg(
            name="splus",
            opt="splus",
            lr=0.003,
            wd=0.0,
            use_right=False,
            use_scheduler=True,
            sched_eta_min=1e-5,
            sched_warmup_frac=0.05,
            ema_decay=0.99,
        )),
        ("dfw-adam-cholesky", TrainCfg(
            name="dfw-adam-cholesky",
            opt="adamw",
            lr=0.001,
            wd=0.01,
            use_right=True,
            pc_damping=1e-4,
            pc_mode="cholesky",
            use_scheduler=True,
            sched_eta_min=1e-5,
            sched_warmup_frac=0.05,
            ema_decay=0.99,
        )),
        ("dfw-muon-cholesky", TrainCfg(
            name="dfw-muon-cholesky",
            opt="muon",
            lr=0.001,
            wd=0.0,
            muon_hidden_lr=0.02,
            muon_aux_lr=1e-3,
            muon_aux_betas=(0.9, 0.95),
            muon_wd=0.005,
            use_right=True,
            pc_damping=1e-4,
            pc_mode="cholesky",
            use_scheduler=True,
            sched_eta_min=1e-5,
            sched_warmup_frac=0.05,
            ema_decay=0.99,
        )) if MUON_AVAILABLE else None,
        ("dfw-signum-cholesky", TrainCfg(
            name="dfw-signum-cholesky",
            opt="signum",
            lr=0.001,
            wd=0.0,
            momentum=0.9,
            use_right=True,
            pc_damping=1e-4,
            pc_mode="cholesky",
            use_scheduler=True,
            sched_eta_min=1e-5,
            sched_warmup_frac=0.05,
            ema_decay=0.99,
        )),
        ("dfw-splus-cholesky", TrainCfg(
            name="dfw-splus-cholesky",
            opt="splus",
            lr=0.001,
            wd=0.0,
            use_right=True,
            pc_damping=1e-4,
            pc_mode="cholesky",
            use_scheduler=True,
            sched_eta_min=1e-5,
            sched_warmup_frac=0.05,
            ema_decay=0.99,
        )),
    ]
    variant_specs = [v for v in variant_specs if v is not None]

    if args.dfw_variants:
        wanted = {v.strip().lower() for v in args.dfw_variants.split(",") if v.strip()}
        variant_specs = [entry for entry in variant_specs if entry[0].lower() in wanted]
        if not variant_specs:
            raise ValueError(f"No dfw variants matched filter {args.dfw_variants!r}")

    per_run_rows = []
    per_run_summary_rows = []

    for variant_name, cfg_template in variant_specs:
        variant_dir = os.path.join(experiment_root, variant_name)
        os.makedirs(variant_dir, exist_ok=True)
        set_fig_dir(variant_dir)

        for seed in data_seeds:
            cfg = replace(cfg_template, name=f"{variant_name}_seed{seed}")
            model, out, curves = run_once(
                env_name, expert_path, od, ad, make_model,
                data_seed=seed, train_cfg=cfg, epochs=epochs, max_T=max_T,
                eval_seeds=eval_seeds, num_traj=NUM_TRAJ, batch_size=batch_size, device=DEVICE
            )

            stats = final_norm_stats(expert_curves, curves)
            epoch_times = out['logs'].get('epoch_time_s', [])
            mean_epoch_time = float(np.mean(epoch_times)) if len(epoch_times) else float("nan")
            median_epoch_time = float(np.median(epoch_times)) if len(epoch_times) else float("nan")
            total_epoch_time = float(np.sum(epoch_times)) if len(epoch_times) else float("nan")
            final_train_loss = float(out['losses'][-1]) if out['losses'] else float("nan")
            final_val_loss = float(out['val_losses'][-1]) if out['val_losses'] else float("nan")

            metrics = {
                "variant": variant_name,
                "data_seed": int(seed),
                "final_train_loss": final_train_loss,
                "final_val_loss": final_val_loss,
                "reward_stats": {k: v for k, v in stats.items() if k != "_raw"},
                "mean_epoch_time_s": mean_epoch_time,
                "median_epoch_time_s": median_epoch_time,
                "total_epoch_time_s": total_epoch_time,
                "train_losses": out['losses'],
                "val_losses": out['val_losses'],
                "epoch_time_s": epoch_times,
            }
            per_run_rows.append(metrics)

            summary_row = {
                "variant": variant_name,
                "data_seed": int(seed),
                "final_train_loss": final_train_loss,
                "final_val_loss": final_val_loss,
                "reward_median": stats["median"],
                "reward_mean": stats["mean"],
                "reward_p10": stats["p10"],
                "reward_p90": stats["p90"],
                "mean_epoch_time_s": mean_epoch_time,
                "median_epoch_time_s": median_epoch_time,
                "total_epoch_time_s": total_epoch_time,
            }
            per_run_summary_rows.append(summary_row)

            metrics_path = os.path.join(variant_dir, f"seed_{seed}_metrics.json")
            with open(metrics_path, "w") as f:
                json.dump(metrics, f, indent=2)

            print(
                f"[{variant_name} | seed {seed}] "
                f"train_loss={final_train_loss:.4f}, val_loss={final_val_loss:.4f}, "
                f"reward_median={stats['median']:.3f}, mean_epoch_time_s={mean_epoch_time:.3f}"
            )

    per_run_csv = os.path.join(experiment_root, "per_run_summary.csv")
    with open(per_run_csv, "w", newline="") as f:
        fieldnames = [
            "variant", "data_seed", "final_train_loss", "final_val_loss",
            "reward_median", "reward_mean", "reward_p10", "reward_p90",
            "mean_epoch_time_s", "median_epoch_time_s", "total_epoch_time_s"
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in per_run_summary_rows:
            writer.writerow(row)

    aggregated_rows = []
    variants = sorted({row["variant"] for row in per_run_summary_rows})
    for variant in variants:
        rows = [row for row in per_run_summary_rows if row["variant"] == variant]

        def nanmean(key: str) -> float:
            vals = [row[key] for row in rows if row[key] == row[key]]
            return float(np.mean(vals)) if vals else float("nan")

        aggregated_rows.append({
            "variant": variant,
            "final_train_loss": nanmean("final_train_loss"),
            "final_val_loss": nanmean("final_val_loss"),
            "reward_median": nanmean("reward_median"),
            "reward_mean": nanmean("reward_mean"),
            "reward_p10": nanmean("reward_p10"),
            "reward_p90": nanmean("reward_p90"),
            "mean_epoch_time_s": nanmean("mean_epoch_time_s"),
            "median_epoch_time_s": nanmean("median_epoch_time_s"),
            "total_epoch_time_s": nanmean("total_epoch_time_s"),
        })

    aggregated_csv = os.path.join(experiment_root, "aggregated_summary.csv")
    with open(aggregated_csv, "w", newline="") as f:
        fieldnames = [
            "variant", "final_train_loss", "final_val_loss",
            "reward_median", "reward_mean", "reward_p10", "reward_p90",
            "mean_epoch_time_s", "median_epoch_time_s", "total_epoch_time_s"
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in aggregated_rows:
            writer.writerow(row)

    make_unified_plots(experiment_root, per_run_rows, aggregated_rows)

    print("\n=== Aggregated Results ===")
    for row in aggregated_rows:
        print(
            f"{row['variant']}: "
            f"train_loss={row['final_train_loss']:.4f}, "
            f"val_loss={row['final_val_loss']:.4f}, "
            f"reward_median={row['reward_median']:.3f}, "
            f"mean_epoch_time_s={row['mean_epoch_time_s']:.3f}"
        )

    eval_seeds_path = os.path.join(experiment_root, "eval_seeds.json")
    with open(eval_seeds_path, "w") as f:
        json.dump(dict(eval_seeds=[int(s) for s in eval_seeds]), f, indent=2)



def run_splus_lr_sweep(args):
    """Run SPlus with multiple learning rates, no tuning."""
    set_seed_all(123)
    presets = build_presets()
    preset = presets.get(args.tasks.split(',')[0], presets['humanoid'])
    
    ENV_NAME = args.env or preset['ENV_NAME']
    EXPERT_PATH = args.expert or preset['EXPERT_PATH']
    OUT_ROOT = args.out_root or preset['OUT_ROOT']
    
    experiment_root = os.path.join(OUT_ROOT, "splus_lr_sweep")
    os.makedirs(experiment_root, exist_ok=True)
    
    NUM_TRAJ = int(args.traj_budgets.split(',')[0])
    data_seeds = [int(s) for s in args.data_seeds.split(",") if s.strip()]
    max_T = int(args.max_T)
    batch_size = int(args.batch_size)
    epochs = int(args.epochs_run)
    
    # Probe dims
    trajs_probe = CollectTrajs(ENV_NAME, EXPERT_PATH, max_T, num_trajectories=5,
                               noise_scale=0.0, prop_noised=0.0, deterministic=True, seed=777)
    loader_probe = TrajLoader(trajs_probe, chunk_len=1, batch_size=4, device=str(DEVICE))
    x0, y0 = next(iter(loader_probe))
    od, ad = x0.shape[1], y0.shape[1]
    
    def make_model():
        return ResidualMLP([od, 512, 512, 512, 512], ad, activation=nn.GELU, use_layernorm=True)
    
    eval_rng = np.random.default_rng(4242)
    eval_seeds = eval_rng.integers(0, 2**32, size=50, dtype=np.uint32)
    expert_curves = compute_expert_curves(ENV_NAME, EXPERT_PATH, max_T, eval_seeds)
    
    # Define learning rates to sweep
    # learning_rates = [1e-6, 1e-5, 5e-5, 1e-4, 3e-4, 5e-4, 1e-3, 3e-3, 7e-3]
    learning_rates = [1e-2, 5e-2, .1]
    
    per_run_rows = []
    per_run_summary_rows = []
    
    for lr in learning_rates:
        variant_name = f"splus_lr{lr:.0e}"
        variant_dir = os.path.join(experiment_root, variant_name)
        os.makedirs(variant_dir, exist_ok=True)
        set_fig_dir(variant_dir)
        
        print(f"\n{'='*60}")
        print(f"Training SPlus with lr={lr}")
        print(f"{'='*60}")
        
        for seed in data_seeds:
            cfg = TrainCfg(
                name=f"splus_lr{lr:.0e}_seed{seed}",
                opt="splus",
                lr=lr,
                wd=0.0,
                use_right=False,
                use_scheduler=True,
                sched_eta_min=1e-5,
                sched_warmup_frac=0.05,
                use_ema=True,
                ema_decay=0.99,
            )
            
            model, out, curves = run_once(
                ENV_NAME, EXPERT_PATH, od, ad, make_model,
                data_seed=seed, train_cfg=cfg, epochs=epochs, max_T=max_T,
                eval_seeds=eval_seeds, num_traj=NUM_TRAJ, 
                batch_size=batch_size, device=DEVICE
            )
            
            stats = final_norm_stats(expert_curves, curves)
            epoch_times = out['logs'].get('epoch_time_s', [])
            mean_epoch_time = float(np.mean(epoch_times)) if len(epoch_times) else float("nan")
            final_train_loss = float(out['losses'][-1]) if out['losses'] else float("nan")
            final_val_loss = float(out['val_losses'][-1]) if out['val_losses'] else float("nan")
            
            metrics = {
                "variant": variant_name,
                "lr": lr,
                "data_seed": int(seed),
                "final_train_loss": final_train_loss,
                "final_val_loss": final_val_loss,
                "reward_stats": {k: v for k, v in stats.items() if k != "_raw"},
                "mean_epoch_time_s": mean_epoch_time,
                "train_losses": out['losses'],
                "val_losses": out['val_losses'],
            }
            per_run_rows.append(metrics)
            
            summary_row = {
                "variant": variant_name,
                "lr": lr,
                "data_seed": int(seed),
                "final_train_loss": final_train_loss,
                "final_val_loss": final_val_loss,
                "reward_median": stats["median"],
                "reward_mean": stats["mean"],
                "reward_p10": stats["p10"],
                "reward_p90": stats["p90"],
                "mean_epoch_time_s": mean_epoch_time,
            }
            per_run_summary_rows.append(summary_row)
            
            # Save per-seed losses
            per_seed_csv = os.path.join(variant_dir, f"seed_{seed}_losses.csv")
            with open(per_seed_csv, "w", newline="") as f:
                fieldnames = ["epoch", "train_loss", "val_loss", "lr"]
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for e in range(len(out['losses'])):
                    lr_e = out.get('lrs', [None]*len(out['losses']))[e]
                    val_e = out.get('val_losses', [None]*len(out['losses']))[e]
                    writer.writerow({
                        "epoch": e+1,
                        "train_loss": out['losses'][e],
                        "val_loss": val_e,
                        "lr": lr_e
                    })
            
            print(f"[{variant_name} | seed {seed}] "
                  f"train_loss={final_train_loss:.4f}, val_loss={final_val_loss:.4f}, "
                  f"reward_median={stats['median']:.3f}")
    
    # Save summary CSVs
    per_run_csv = os.path.join(experiment_root, "per_run_summary.csv")
    with open(per_run_csv, "w", newline="") as f:
        fieldnames = ["variant", "lr", "data_seed", "final_train_loss", "final_val_loss",
                      "reward_median", "reward_mean", "reward_p10", "reward_p90", "mean_epoch_time_s"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in per_run_summary_rows:
            writer.writerow(row)
    
    # Aggregate across seeds
    aggregated_rows = []
    variants = sorted(set(row["variant"] for row in per_run_summary_rows))
    for variant in variants:
        rows = [row for row in per_run_summary_rows if row["variant"] == variant]
        def nanmean(key):
            vals = [row[key] for row in rows if row[key] == row[key]]
            return float(np.mean(vals)) if vals else float("nan")
        
        aggregated_rows.append({
            "variant": variant,
            "lr": rows[0]["lr"],
            "final_train_loss": nanmean("final_train_loss"),
            "final_val_loss": nanmean("final_val_loss"),
            "reward_median": nanmean("reward_median"),
            "reward_mean": nanmean("reward_mean"),
            "mean_epoch_time_s": nanmean("mean_epoch_time_s"),
        })
    
    agg_csv = os.path.join(experiment_root, "aggregated_summary.csv")
    with open(agg_csv, "w", newline="") as f:
        fieldnames = ["variant", "lr", "final_train_loss", "final_val_loss",
                      "reward_median", "reward_mean", "mean_epoch_time_s"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in aggregated_rows:
            writer.writerow(row)
    
    # Make plots
    make_unified_plots(experiment_root, per_run_rows, aggregated_rows)
    
    print("\n=== Aggregated Results ===")
    for row in aggregated_rows:
        print(f"{row['variant']}: train_loss={row['final_train_loss']:.4f}, "
              f"reward_median={row['reward_median']:.3f}")


def run_dfw_splus_sweep(args):
    """Run DFW+SPlus (Right-preconditioned SPlus) with LR and damping sweep, no tuning."""
    set_seed_all(123)
    presets = build_presets()
    preset = presets.get(args.tasks.split(',')[0], presets['humanoid'])
    
    ENV_NAME = args.env or preset['ENV_NAME']
    EXPERT_PATH = args.expert or preset['EXPERT_PATH']
    OUT_ROOT = args.out_root or preset['OUT_ROOT']
    
    experiment_root = os.path.join(OUT_ROOT, "dfw_splus_sweep")
    os.makedirs(experiment_root, exist_ok=True)
    
    NUM_TRAJ = int(args.traj_budgets.split(',')[0])
    data_seeds = [int(s) for s in args.data_seeds.split(",") if s.strip()]
    max_T = int(args.max_T)
    batch_size = int(args.batch_size)
    epochs = int(args.epochs_run)
    
    # Probe dims
    trajs_probe = CollectTrajs(ENV_NAME, EXPERT_PATH, max_T, num_trajectories=5,
                               noise_scale=0.0, prop_noised=0.0, deterministic=True, seed=777)
    loader_probe = TrajLoader(trajs_probe, chunk_len=1, batch_size=4, device=str(DEVICE))
    x0, y0 = next(iter(loader_probe))
    od, ad = x0.shape[1], y0.shape[1]
    
    def make_model():
        return ResidualMLP([od, 512, 512, 512, 512], ad, activation=nn.GELU, use_layernorm=True)
    
    eval_rng = np.random.default_rng(4242)
    eval_seeds = eval_rng.integers(0, 2**32, size=50, dtype=np.uint32)
    expert_curves = compute_expert_curves(ENV_NAME, EXPERT_PATH, max_T, eval_seeds)
    
    # Define hyperparameter grid
    learning_rates = [1e-6, 1e-5, 5e-5, 1e-4, 3e-4, 5e-4, 1e-3, 3e-3, 7e-3, 1e-2, 5e-2]
    damping_values = [1e-5, 1e-4, 1e-3]
    pc_modes = ['cholesky']  # Can add 'diag', 'rank1', 'rankk' if desired
    
    per_run_rows = []
    per_run_summary_rows = []
    
    for lr in learning_rates:
        for damping in damping_values:
            for pc_mode in pc_modes:
                variant_name = f"dfw_splus_lr{lr:.0e}_damp{damping:.0e}_{pc_mode}"
                variant_dir = os.path.join(experiment_root, variant_name)
                os.makedirs(variant_dir, exist_ok=True)
                set_fig_dir(variant_dir)
                
                print(f"\n{'='*60}")
                print(f"Training DFW+SPlus: lr={lr}, damping={damping}, mode={pc_mode}")
                print(f"{'='*60}")
                
                for seed in data_seeds:
                    cfg = TrainCfg(
                        name=f"{variant_name}_seed{seed}",
                        opt="splus",
                        lr=lr,
                        wd=0.0,
                        use_right=True,
                        pc_damping=damping,
                        pc_mode=pc_mode,
                        pc_diag=(pc_mode == 'diag'),
                        pc_rank_k=8,
                        use_scheduler=True,
                        sched_eta_min=1e-5,
                        sched_warmup_frac=0.05,
                        use_ema=True,
                        ema_decay=0.99,
                    )
                    
                    model, out, curves = run_once(
                        ENV_NAME, EXPERT_PATH, od, ad, make_model,
                        data_seed=seed, train_cfg=cfg, epochs=epochs, max_T=max_T,
                        eval_seeds=eval_seeds, num_traj=NUM_TRAJ, 
                        batch_size=batch_size, device=DEVICE
                    )
                    
                    stats = final_norm_stats(expert_curves, curves)
                    epoch_times = out['logs'].get('epoch_time_s', [])
                    mean_epoch_time = float(np.mean(epoch_times)) if len(epoch_times) else float("nan")
                    final_train_loss = float(out['losses'][-1]) if out['losses'] else float("nan")
                    final_val_loss = float(out['val_losses'][-1]) if out['val_losses'] else float("nan")
                    
                    metrics = {
                        "variant": variant_name,
                        "lr": lr,
                        "damping": damping,
                        "pc_mode": pc_mode,
                        "data_seed": int(seed),
                        "final_train_loss": final_train_loss,
                        "final_val_loss": final_val_loss,
                        "reward_stats": {k: v for k, v in stats.items() if k != "_raw"},
                        "mean_epoch_time_s": mean_epoch_time,
                        "train_losses": out['losses'],
                        "val_losses": out['val_losses'],
                    }
                    per_run_rows.append(metrics)
                    
                    summary_row = {
                        "variant": variant_name,
                        "lr": lr,
                        "damping": damping,
                        "pc_mode": pc_mode,
                        "data_seed": int(seed),
                        "final_train_loss": final_train_loss,
                        "final_val_loss": final_val_loss,
                        "reward_median": stats["median"],
                        "reward_mean": stats["mean"],
                        "reward_p10": stats["p10"],
                        "reward_p90": stats["p90"],
                        "mean_epoch_time_s": mean_epoch_time,
                    }
                    per_run_summary_rows.append(summary_row)
                    
                    # Save per-seed losses
                    per_seed_csv = os.path.join(variant_dir, f"seed_{seed}_losses.csv")
                    with open(per_seed_csv, "w", newline="") as f:
                        fieldnames = ["epoch", "train_loss", "val_loss", "lr"]
                        writer = csv.DictWriter(f, fieldnames=fieldnames)
                        writer.writeheader()
                        for e in range(len(out['losses'])):
                            lr_e = out.get('lrs', [None]*len(out['losses']))[e]
                            val_e = out.get('val_losses', [None]*len(out['losses']))[e]
                            writer.writerow({
                                "epoch": e+1,
                                "train_loss": out['losses'][e],
                                "val_loss": val_e,
                                "lr": lr_e
                            })
                    
                    print(f"[{variant_name} | seed {seed}] "
                          f"train_loss={final_train_loss:.4f}, val_loss={final_val_loss:.4f}, "
                          f"reward_median={stats['median']:.3f}")
    
    # Save summary CSVs
    per_run_csv = os.path.join(experiment_root, "per_run_summary.csv")
    with open(per_run_csv, "w", newline="") as f:
        fieldnames = ["variant", "lr", "damping", "pc_mode", "data_seed", 
                      "final_train_loss", "final_val_loss",
                      "reward_median", "reward_mean", "reward_p10", "reward_p90", 
                      "mean_epoch_time_s"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in per_run_summary_rows:
            writer.writerow(row)
    
    # Aggregate across seeds
    aggregated_rows = []
    variants = sorted(set(row["variant"] for row in per_run_summary_rows))
    for variant in variants:
        rows = [row for row in per_run_summary_rows if row["variant"] == variant]
        def nanmean(key):
            vals = [row[key] for row in rows if row[key] == row[key]]
            return float(np.mean(vals)) if vals else float("nan")
        
        aggregated_rows.append({
            "variant": variant,
            "lr": rows[0]["lr"],
            "damping": rows[0]["damping"],
            "pc_mode": rows[0]["pc_mode"],
            "final_train_loss": nanmean("final_train_loss"),
            "final_val_loss": nanmean("final_val_loss"),
            "reward_median": nanmean("reward_median"),
            "reward_mean": nanmean("reward_mean"),
            "mean_epoch_time_s": nanmean("mean_epoch_time_s"),
        })
    
    agg_csv = os.path.join(experiment_root, "aggregated_summary.csv")
    with open(agg_csv, "w", newline="") as f:
        fieldnames = ["variant", "lr", "damping", "pc_mode", "final_train_loss", 
                      "final_val_loss", "reward_median", "reward_mean", "mean_epoch_time_s"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in aggregated_rows:
            writer.writerow(row)
    
    # Make plots
    make_unified_plots(experiment_root, per_run_rows, aggregated_rows)
    
    print("\n=== Aggregated Results ===")
    for row in aggregated_rows:
        print(f"{row['variant']}: train_loss={row['final_train_loss']:.4f}, "
              f"reward_median={row['reward_median']:.3f}, "
              f"epoch_time={row['mean_epoch_time_s']:.2f}s")



# -------------------------
# CLI and main
# -------------------------
def build_presets():
    return {
        "walker": dict(ENV_NAME='Walker2d-v5', EXPERT_PATH='experts/Walker2D-v5-SAC-Expert', OUT_ROOT='sweep-walker'),
        "halfcheetah": dict(ENV_NAME='HalfCheetah-v5', EXPERT_PATH='experts/HalfCheetah-v5', OUT_ROOT='sweep-halfcheetah'),
        "humanoid": dict(ENV_NAME='Humanoid-v5', EXPERT_PATH='experts/Humanoid-TQC-v5', OUT_ROOT='sweep-humanoid'),
    }

def parse_args():
    p = argparse.ArgumentParser(description="Right-preconditioning BC sweep with EMA, validation, and tuning.")
    p.add_argument("--mode", choices=("tune", "direct", "dfw_humanoid", "splus_lr_sweep", "dfw_splus_sweep"), default="tune",
                   help="Run mode: direct (no tuning), tune, dfw_humanoid, splus_lr_sweep, or dfw_splus_sweep")
    # p.add_argument("--mode", choices=("tune", "dfw_humanoid", "splus_lr_sweep"), default="tune",
    #                help="Run autotuned sweeps ('tune'), humanoid DFW experiment, or SPlus LR sweep")
    
    # p.add_argument("--mode", choices=("tune", "dfw_humanoid"), default="tune",
    #                help="Run autotuned sweeps ('tune') or the fixed humanoid DFW experiment.")
    p.add_argument("--tasks", type=str, default="ant",
                   help="Comma-separated list of presets: walker,halfcheetah,humanoid")
    p.add_argument("--env", type=str, default=None, help="Override single-run ENV_NAME")
    p.add_argument("--expert", type=str, default=None, help="Override single-run EXPERT_PATH")
    p.add_argument("--out-root", type=str, default=None, help="Override single-run OUT_ROOT directory")
    p.add_argument("--traj-budgets", type=str, default="50")
    p.add_argument("--data-seeds", type=str, default="1,2,3,4,5")
    p.add_argument("--epochs-tune", type=int, default=60)
    p.add_argument("--epochs-run", type=int, default=1500)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--max-T", type=int, default=300)
    p.add_argument("--dfw-variants", type=str, default=None,
                   help="Comma-separated subset of dfw_humanoid variants to execute (e.g. 'dfw-adam-cholesky').")
    p.add_argument("--skip-tuning-if-exists", action="store_true", default=False)
    p.add_argument("--force-reload-from", type=str, default=None,
                   help="Path to a sweep root that already contains best_hparams.json per traj_* dir; overrides skip flag.")
    p.add_argument("--splus-lr", type=float, default=None,
               help="Override LR for SPlus/AdaMuon runs.")
    p.add_argument("--splus-wd", type=float, default=None,
           help="Override weight decay for SPlus/AdaMuon runs.")
    p.add_argument("--splus-damping", type=float, default=None,
               help="Override damping for right-preconditioning.")
    p.add_argument("--only-splus-pair", action="store_true", default=False,
               help="If set, run ONLY SPlus + DoPe+SPlus (using tuned hparams) and skip other methods.")

    # AdaMuon-specific arguments
    p.add_argument("--use-adamuon", action="store_true", default=False,
               help="Use AdaMuon optimizer instead of SPlus.")
    p.add_argument("--adamuon-momentum", type=float, default=0.95,
               help="Momentum for AdaMuon optimizer.")
    p.add_argument("--adamuon-ns-steps", type=int, default=5,
               help="Newton-Schulz iteration steps for AdaMuon.")

    # Post-step preconditioning
    p.add_argument("--pc-apply-mode", type=str, default="pre", choices=["pre", "post"],
               help="Preconditioning mode: 'pre' (modify grad) or 'post' (modify update).")

    return p.parse_args()


def run_direct(args):
    """
    Direct training mode: skip tuning entirely, run with fixed hyperparameters.
    Runs both base optimizer and DoPe+optimizer variants.
    """
    set_seed_all(123)
    presets = build_presets()
    task_key = args.tasks.split(",")[0].strip().lower()

    if task_key not in presets:
        raise ValueError(f"Unknown preset '{task_key}'. Choose from: {list(presets.keys())}")

    task = presets[task_key]
    ENV_NAME = task['ENV_NAME']
    EXPERT_PATH = task['EXPERT_PATH']
    OUT_ROOT = args.out_root or f"direct-{task_key}"

    os.makedirs(OUT_ROOT, exist_ok=True)

    MAX_T = int(args.max_T)
    BATCH_SIZE = int(args.batch_size)
    EPOCHS = int(args.epochs_run)
    TRAJ_BUDGETS = [int(x) for x in args.traj_budgets.split(",")]
    DATA_SEEDS = [int(x) for x in args.data_seeds.split(",")]

    # Eval seeds
    rng = np.random.default_rng(4242)
    EVAL_SEEDS = rng.integers(0, 2**32, size=50, dtype=np.uint32)

    # Probe dims
    trajs_probe = CollectTrajs(ENV_NAME, EXPERT_PATH, MAX_T, num_trajectories=5,
                               noise_scale=0.0, prop_noised=0.0, deterministic=True, seed=777)
    loader_probe = TrajLoader(trajs_probe, chunk_len=1, batch_size=4, device=str(DEVICE))
    x0, y0 = next(iter(loader_probe))
    od, ad = x0.shape[1], y0.shape[1]
    print(f"[Direct] Task: {task_key}, obs_dim={od}, act_dim={ad}")

    def make_model():
        return ResidualMLP([od, 512, 512, 512, 512], ad, activation=nn.GELU, use_layernorm=True)

    # Determine optimizer
    base_opt = "adamuon" if args.use_adamuon else "splus"
    base_name = "AdaMuon" if args.use_adamuon else "SPlus"
    # AdaMuon uses constant LR (no scheduler)
    use_sched = not args.use_adamuon

    # Per-traj best hparams (base_lr, base_wd, dope_lr, dope_wd, dope_damping)
    # Determined from prior sweeps; used when --use-adamuon is set and no --splus-lr override.
    ADAMUON_BEST_HPARAMS = {
        # Hparams from adamuon-halfcheetah.csv sweep (single seed=1).
        # For each traj: best AdaMuon config + best DoPe+AdaMuon config (independently optimal).
        # At traj=30,40 AdaMuon wins outright; we still run both to get full curves.
        "halfcheetah": {
            10: dict(base_lr=0.01,  base_wd=0.01, dope_lr=0.01,  dope_wd=0.01,  dope_damping=0.001),
            20: dict(base_lr=0.01,  base_wd=0.01, dope_lr=0.01,  dope_wd=0.01,  dope_damping=0.01),
            # traj=30: AdaMuon lr=0.001/wd=0.01 (0.198) vs DoPe+ lr=0.001/wd=0.01/d=0.001 (0.872) — large gap, DoPe+ clearly wins
            30: dict(base_lr=0.001, base_wd=0.01, dope_lr=0.001, dope_wd=0.01,  dope_damping=0.001),
            # traj=40: AdaMuon lr=0.001/wd=0.01 (0.765) vs DoPe+ lr=0.001/wd=0.01/d=0.001 (0.931) — large gap, DoPe+ clearly wins
            40: dict(base_lr=0.001, base_wd=0.01, dope_lr=0.001, dope_wd=0.01,  dope_damping=0.001),
            50: dict(base_lr=0.003, base_wd=0.01, dope_lr=0.003, dope_wd=0.01,  dope_damping=0.001),
        },
        "humanoid": {
            10: dict(base_lr=0.001, base_wd=0.01, dope_lr=0.001, dope_wd=0.01, dope_damping=0.001),
            20: dict(base_lr=0.001, base_wd=0.01, dope_lr=0.001, dope_wd=0.01, dope_damping=0.001),
            30: dict(base_lr=0.001, base_wd=0.01, dope_lr=0.001, dope_wd=0.01, dope_damping=0.001),
            40: dict(base_lr=0.001, base_wd=0.01, dope_lr=0.001, dope_wd=0.01, dope_damping=0.001),
            50: dict(base_lr=0.001, base_wd=0.01, dope_lr=0.001, dope_wd=0.01, dope_damping=0.001),
        },
    }

    print(f"[Direct] args.use_adamuon={args.use_adamuon}, args.splus_lr={args.splus_lr}")

    all_results = []
    # Store full data for plotting
    results_by_traj: Dict[int, Dict[str, Dict]] = {}  # traj -> method -> {losses, val_losses, curves}

    for NUM_TRAJ in TRAJ_BUDGETS:
        print(f"\n{'='*60}")
        print(f"[Direct] Trajectory budget: {NUM_TRAJ}")
        print(f"{'='*60}")

        traj_dir = os.path.join(OUT_ROOT, f"traj_{NUM_TRAJ}")
        os.makedirs(traj_dir, exist_ok=True)

        results_by_traj[NUM_TRAJ] = {}
        pooled_raw_rewards_traj: Dict[str, list] = {}  # method -> list of per-traj rewards across seeds
        expert_curves = compute_expert_curves(ENV_NAME, EXPERT_PATH, MAX_T, EVAL_SEEDS)

        # Build configs for this traj budget
        if args.use_adamuon and args.splus_lr is None:
            # Use per-traj best hparams if available, else fall back to grid
            task_hparams = ADAMUON_BEST_HPARAMS.get(task_key, {})
            if NUM_TRAJ in task_hparams:
                hp = task_hparams[NUM_TRAJ]
                configs = [
                    TrainCfg(
                        name=base_name,
                        opt=base_opt,
                        lr=hp["base_lr"],
                        wd=hp["base_wd"],
                        use_right=False,
                        use_scheduler=use_sched,
                        use_ema=True,
                        ema_decay=0.99,
                        adamuon_momentum=getattr(args, 'adamuon_momentum', 0.95),
                        adamuon_ns_steps=getattr(args, 'adamuon_ns_steps', 5),
                    ),
                    TrainCfg(
                        name=f"DoPe+{base_name}",
                        opt=base_opt,
                        lr=hp["dope_lr"],
                        wd=hp["dope_wd"],
                        use_right=True,
                        pc_damping=hp["dope_damping"],
                        pc_apply_mode=args.pc_apply_mode,
                        use_scheduler=use_sched,
                        use_ema=True,
                        ema_decay=0.99,
                        adamuon_momentum=getattr(args, 'adamuon_momentum', 0.95),
                        adamuon_ns_steps=getattr(args, 'adamuon_ns_steps', 5),
                    ),
                ]
                print(f"[Direct] Using hardcoded best hparams for traj={NUM_TRAJ}:")
                print(f"  {base_name}: lr={hp['base_lr']}, wd={hp['base_wd']}")
                print(f"  DoPe+{base_name}: lr={hp['dope_lr']}, wd={hp['dope_wd']}, damping={hp['dope_damping']}")
            else:
                # Grid sweep fallback
                LR_GRID = [0.001, 0.003, 0.01]
                WD_GRID = [0.01]
                DAMPING_GRID = [1e-3, 1e-2]
                configs = []
                for lr in LR_GRID:
                    for wd in WD_GRID:
                        configs.append(TrainCfg(
                            name=f"{base_name}_lr{lr}_wd{wd}",
                            opt=base_opt, lr=lr, wd=wd,
                            use_right=False, use_scheduler=use_sched,
                            use_ema=True, ema_decay=0.99,
                            adamuon_momentum=getattr(args, 'adamuon_momentum', 0.95),
                            adamuon_ns_steps=getattr(args, 'adamuon_ns_steps', 5),
                        ))
                        for damping in DAMPING_GRID:
                            configs.append(TrainCfg(
                                name=f"DoPe+{base_name}_lr{lr}_wd{wd}_d{damping}",
                                opt=base_opt, lr=lr, wd=wd,
                                use_right=True, pc_damping=damping,
                                pc_apply_mode=args.pc_apply_mode,
                                use_scheduler=use_sched, use_ema=True, ema_decay=0.99,
                                adamuon_momentum=getattr(args, 'adamuon_momentum', 0.95),
                                adamuon_ns_steps=getattr(args, 'adamuon_ns_steps', 5),
                            ))
                print(f"[Direct] No hardcoded hparams for traj={NUM_TRAJ}, running grid sweep ({len(configs)} configs)")
        else:
            # Single config from CLI args
            lr = args.splus_lr or 0.05
            wd = args.splus_wd or 0.1
            damping = args.splus_damping or 1e-4
            configs = [
                TrainCfg(
                    name=f"{base_name}_lr{lr}_wd{wd}",
                    opt=base_opt, lr=lr, wd=wd,
                    use_right=False, use_scheduler=use_sched,
                    use_ema=True, ema_decay=0.99,
                    adamuon_momentum=getattr(args, 'adamuon_momentum', 0.95),
                    adamuon_ns_steps=getattr(args, 'adamuon_ns_steps', 5),
                ),
                TrainCfg(
                    name=f"DoPe+{base_name}_lr{lr}_wd{wd}_d{damping}",
                    opt=base_opt, lr=lr, wd=wd,
                    use_right=True, pc_damping=damping,
                    pc_apply_mode=args.pc_apply_mode,
                    use_scheduler=use_sched, use_ema=True, ema_decay=0.99,
                    adamuon_momentum=getattr(args, 'adamuon_momentum', 0.95),
                    adamuon_ns_steps=getattr(args, 'adamuon_ns_steps', 5),
                ),
            ]
            print(f"[Direct] Running SINGLE CONFIG: lr={lr}, wd={wd}, damping={damping}")

        print(f"[Direct] Total configs to run: {len(configs)}")

        for data_seed in DATA_SEEDS:
            print(f"\n--- Data seed: {data_seed} ---")

            for cfg in configs:
                print(f"\n>>> Training {cfg.name} (lr={cfg.lr}, wd={cfg.wd}, right={cfg.use_right})")

                model, out, curves = run_once(
                    ENV_NAME, EXPERT_PATH, od, ad, make_model,
                    data_seed, cfg, EPOCHS, MAX_T, EVAL_SEEDS,
                    num_traj=NUM_TRAJ, batch_size=BATCH_SIZE, device=DEVICE
                )

                # Compute stats
                stats = final_norm_stats(expert_curves, curves)

                # Accumulate raw per-trajectory rewards for bootstrapping
                if cfg.name not in pooled_raw_rewards_traj:
                    pooled_raw_rewards_traj[cfg.name] = []
                pooled_raw_rewards_traj[cfg.name].extend(stats["_raw"].tolist())

                # Store full curves for plotting
                if cfg.name not in results_by_traj[NUM_TRAJ]:
                    results_by_traj[NUM_TRAJ][cfg.name] = {
                        'losses': [], 'val_losses': [], 'curves': [], 'cfg': cfg
                    }
                results_by_traj[NUM_TRAJ][cfg.name]['losses'].append(out['losses'])
                results_by_traj[NUM_TRAJ][cfg.name]['val_losses'].append(out.get('val_losses', []))
                results_by_traj[NUM_TRAJ][cfg.name]['curves'].append(curves)

                result = {
                    'traj_budget': NUM_TRAJ,
                    'data_seed': data_seed,
                    'method': cfg.name,
                    'lr': cfg.lr,
                    'wd': cfg.wd,
                    'damping': cfg.pc_damping if cfg.use_right else None,
                    'final_train_loss': out['losses'][-1] if out['losses'] else float('nan'),
                    'final_val_loss': out['val_losses'][-1] if out['val_losses'] else float('nan'),
                    'reward_median': stats['median'],
                    'reward_mean': stats['mean'],
                }
                all_results.append(result)
                print(f"    → median={stats['median']:.3f}, mean={stats['mean']:.3f}, "
                      f"train_loss={result['final_train_loss']:.4f}")

        # ===== Generate plots for this trajectory budget =====
        set_fig_dir(traj_dir)
        t = np.arange(expert_curves.shape[1])
        methods_this_traj = list(results_by_traj[NUM_TRAJ].keys())

        # Separate base vs DoPe+ methods
        base_methods = [m for m in methods_this_traj if "DoPe+" not in m]
        dope_methods = [m for m in methods_this_traj if "DoPe+" in m]

        # --- Plot: Training Loss (log y) ---
        plt.figure(figsize=(10, 5))
        for method in methods_this_traj:
            pack = results_by_traj[NUM_TRAJ][method]
            seqs = pack['losses']
            if not seqs:
                continue
            lens = [len(x) for x in seqs]
            Lmax = max(lens)
            arr = np.full((len(seqs), Lmax), np.nan)
            for j, seq in enumerate(seqs):
                arr[j, :len(seq)] = seq
            med = np.nanmedian(arr, axis=0)
            color = _get_method_color(method)
            style = _get_method_style(method)
            plt.plot(med, label=method, color=color, **style)
        plt.xlabel("Epoch", color=NEUTRAL_DARK_GREY)
        plt.ylabel("Train MSE", color=NEUTRAL_DARK_GREY)
        plt.yscale("log")
        plt.title(f"Training Loss — traj={NUM_TRAJ} — {task_key}", color=NEUTRAL_DARK_GREY)
        plt.grid(True, alpha=0.3, color=NEUTRAL_MEDIUM_GREY)
        plt.legend(loc="upper right", fontsize=7, ncol=2)
        plt.tight_layout()
        savefig(f"train_loss_traj{NUM_TRAJ}.png")
        plt.show()

        # --- Plot: Validation Loss (log y) ---
        plt.figure(figsize=(10, 5))
        for method in methods_this_traj:
            pack = results_by_traj[NUM_TRAJ][method]
            seqs = pack['val_losses']
            if not seqs or not any(seqs):
                continue
            lens = [len(x) for x in seqs if x]
            if not lens:
                continue
            Lmax = max(lens)
            arr = np.full((len(seqs), Lmax), np.nan)
            for j, seq in enumerate(seqs):
                if seq:
                    arr[j, :len(seq)] = seq
            med = np.nanmedian(arr, axis=0)
            color = _get_method_color(method)
            style = _get_method_style(method)
            plt.plot(med, label=method, color=color, **style)
        plt.xlabel("Epoch", color=NEUTRAL_DARK_GREY)
        plt.ylabel("Val MSE", color=NEUTRAL_DARK_GREY)
        plt.yscale("log")
        plt.title(f"Validation Loss — traj={NUM_TRAJ} — {task_key}", color=NEUTRAL_DARK_GREY)
        plt.grid(True, alpha=0.3, color=NEUTRAL_MEDIUM_GREY)
        plt.legend(loc="upper right", fontsize=7, ncol=2)
        plt.tight_layout()
        savefig(f"val_loss_traj{NUM_TRAJ}.png")
        plt.show()

        # --- Plot: Normalized Return (all methods) ---
        plt.figure(figsize=(10, 5))
        for method in methods_this_traj:
            pack = results_by_traj[NUM_TRAJ][method]
            if not pack['curves']:
                continue
            stacked = np.stack(pack['curves'], axis=0).reshape(-1, pack['curves'][0].shape[-1])
            med, p10, p90 = paired_normalized_curves(expert_curves, stacked)
            color = _get_method_color(method)
            style = _get_method_style(method)
            plt.plot(t, med, label=method, color=color, **style)
            plt.fill_between(t, p10, p90, color=color, alpha=0.1)
        plt.axhline(1.0, ls='--', color=NEUTRAL_DARK_GREY, lw=1, label='Expert = 1')
        plt.ylim(0, 1.1)
        plt.xlabel("Timestep", color=NEUTRAL_DARK_GREY)
        plt.ylabel("Normalized cumulative reward", color=NEUTRAL_DARK_GREY)
        plt.title(f"Normalized Return — traj={NUM_TRAJ} — {task_key}", color=NEUTRAL_DARK_GREY)
        plt.grid(True, alpha=0.3, color=NEUTRAL_MEDIUM_GREY)
        plt.legend(loc="lower right", fontsize=7, ncol=2)
        plt.tight_layout()
        savefig(f"normalized_returns_traj{NUM_TRAJ}.png")
        plt.show()

        # --- Plot: Base vs DoPe+ comparison (bar chart for this traj) ---
        plt.figure(figsize=(10, max(4, len(methods_this_traj) * 0.25)))
        method_scores = {}
        for method in methods_this_traj:
            pack = results_by_traj[NUM_TRAJ][method]
            if pack['curves']:
                stacked = np.stack(pack['curves'], axis=0).reshape(-1, pack['curves'][0].shape[-1])
                stats = final_norm_stats(expert_curves, stacked)
                method_scores[method] = stats['median']
        sorted_methods = sorted(method_scores.items(), key=lambda x: x[1], reverse=True)
        names = [x[0] for x in sorted_methods]
        scores = [x[1] for x in sorted_methods]
        colors = [_get_method_color(n) for n in names]
        y_pos = np.arange(len(names))
        plt.barh(y_pos, scores, color=colors)
        plt.yticks(y_pos, names, fontsize=8)
        plt.xlabel("Normalized Return (median)", color=NEUTRAL_DARK_GREY)
        plt.title(f"Config Comparison — traj={NUM_TRAJ} — {task_key}", color=NEUTRAL_DARK_GREY)
        plt.xlim(0, 1.1)
        plt.axvline(1.0, ls='--', color=NEUTRAL_DARK_GREY, lw=1, alpha=0.5)
        plt.grid(True, alpha=0.3, axis='x', color=NEUTRAL_MEDIUM_GREY)
        plt.tight_layout()
        savefig(f"config_comparison_traj{NUM_TRAJ}.png")
        plt.show()

        print(f"[Direct] Plots saved to {traj_dir}")

        # ===== Save per-traj bootstrap data (raw_rewards.npz, bootstrap_reward_results.csv, multi_seed_results.csv) =====
        # multi_seed_results.csv
        agg_csv = os.path.join(traj_dir, "multi_seed_results.csv")
        with open(agg_csv, "w", newline="") as f:
            fieldnames_ms = ["method", "seed", "final_norm_median", "final_norm_mean",
                             "final_norm_p10", "final_norm_p90", "final_train_loss", "final_val_loss"]
            w = csv.DictWriter(f, fieldnames=fieldnames_ms); w.writeheader()
            for r in all_results:
                if r['traj_budget'] != NUM_TRAJ:
                    continue
                pack = results_by_traj[NUM_TRAJ].get(r['method'], {})
                si = DATA_SEEDS.index(r['data_seed']) if r['data_seed'] in DATA_SEEDS else -1
                if si >= 0 and si < len(pack.get('curves', [])):
                    seed_curves = pack['curves'][si]
                    seed_stats = final_norm_stats(expert_curves, seed_curves)
                else:
                    seed_stats = {"median": float("nan"), "mean": float("nan"), "p10": float("nan"), "p90": float("nan")}
                w.writerow({
                    "method": r['method'], "seed": r['data_seed'],
                    "final_norm_median": seed_stats["median"], "final_norm_mean": seed_stats["mean"],
                    "final_norm_p10": seed_stats["p10"], "final_norm_p90": seed_stats["p90"],
                    "final_train_loss": r['final_train_loss'], "final_val_loss": r['final_val_loss'],
                })
        print(f"[saved] {agg_csv}")

        # raw_rewards.npz
        raw_npz_path = os.path.join(traj_dir, "raw_rewards.npz")
        raw_npz_dict = {}
        for method, pack in results_by_traj[NUM_TRAJ].items():
            safe_method = method.replace("+", "_").replace(" ", "_")
            for si, s in enumerate(DATA_SEEDS):
                if si < len(pack['curves']):
                    seed_curves = pack['curves'][si]
                    seed_stats = final_norm_stats(expert_curves, seed_curves)
                    raw_npz_dict[f"{safe_method}__seed{s}"] = seed_stats["_raw"].astype(np.float32)
            if method in pooled_raw_rewards_traj:
                raw_npz_dict[f"{safe_method}__pooled"] = np.array(pooled_raw_rewards_traj[method], dtype=np.float32)
        np.savez(raw_npz_path, **raw_npz_dict)
        print(f"[saved] {raw_npz_path}  (keys: {list(raw_npz_dict.keys())})")

        # bootstrap_reward_results.csv
        boot_csv = os.path.join(traj_dir, "bootstrap_reward_results.csv")
        with open(boot_csv, "w", newline="") as f:
            boot_fieldnames = ["method", "n_pooled", "boot_p10", "boot_p50", "boot_p90",
                               "boot_mean", "boot_std", "mean_final_train_loss", "mean_final_val_loss"]
            wb = csv.DictWriter(f, fieldnames=boot_fieldnames); wb.writeheader()
            for method, raw_list in pooled_raw_rewards_traj.items():
                raw_arr = np.array(raw_list, dtype=np.float64)
                bstats = bootstrap_reward_stats(raw_arr)
                pack = results_by_traj[NUM_TRAJ][method]
                mean_train = float(np.mean([ls[-1] for ls in pack['losses'] if ls]))
                mean_val = float(np.mean([ls[-1] for ls in pack['val_losses'] if ls]))
                wb.writerow({
                    "method": method,
                    "n_pooled": bstats["n_pooled"],
                    "boot_p10": bstats["boot_p10"],
                    "boot_p50": bstats["boot_p50"],
                    "boot_p90": bstats["boot_p90"],
                    "boot_mean": bstats["boot_mean"],
                    "boot_std": bstats["boot_std"],
                    "mean_final_train_loss": mean_train,
                    "mean_final_val_loss": mean_val,
                })
        print(f"[saved] {boot_csv}")

    # Save results
    results_csv = os.path.join(OUT_ROOT, "results.csv")
    with open(results_csv, "w", newline="") as f:
        fieldnames = ['traj_budget', 'data_seed', 'method', 'lr', 'wd', 'damping',
                      'final_train_loss', 'final_val_loss', 'reward_median', 'reward_mean']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in all_results:
            writer.writerow(row)

    print(f"\n[Direct] Results saved to {results_csv}")

    # Print summary by config
    print("\n" + "="*60)
    print("SUMMARY BY CONFIG (averaged over seeds and traj budgets)")
    print("="*60)
    config_scores = {}
    for cfg in configs:
        method_results = [r for r in all_results if r['method'] == cfg.name]
        if method_results:
            avg_median = np.mean([r['reward_median'] for r in method_results])
            avg_mean = np.mean([r['reward_mean'] for r in method_results])
            config_scores[cfg.name] = avg_median
            print(f"{cfg.name:40s}: median={avg_median:.3f}, mean={avg_mean:.3f}")

    # Find best configs
    print("\n" + "="*60)
    print("BEST CONFIGS")
    print("="*60)
    # Best base (no DoPe+)
    base_scores = {k: v for k, v in config_scores.items() if "DoPe+" not in k}
    if base_scores:
        best_base = max(base_scores, key=base_scores.get)
        print(f"Best {base_name}: {best_base} (median={base_scores[best_base]:.3f})")
    # Best DoPe+
    dope_scores = {k: v for k, v in config_scores.items() if "DoPe+" in k}
    if dope_scores:
        best_dope = max(dope_scores, key=dope_scores.get)
        print(f"Best DoPe+{base_name}: {best_dope} (median={dope_scores[best_dope]:.3f})")

    # ===== Generate plots =====
    set_fig_dir(OUT_ROOT)

    # Plot 1: Bar chart of all configs (sorted by score)
    if config_scores:
        sorted_configs = sorted(config_scores.items(), key=lambda x: x[1], reverse=True)
        names = [x[0] for x in sorted_configs]
        scores = [x[1] for x in sorted_configs]
        colors = [_get_method_color(n) for n in names]

        plt.figure(figsize=(12, max(6, len(names) * 0.3)))
        y_pos = np.arange(len(names))
        plt.barh(y_pos, scores, color=colors)
        plt.yticks(y_pos, names, fontsize=8)
        plt.xlabel("Normalized Return (median)", color=NEUTRAL_DARK_GREY)
        plt.title(f"Config Comparison — {task_key}", color=NEUTRAL_DARK_GREY)
        plt.xlim(0, 1.1)
        plt.axvline(1.0, ls='--', color=NEUTRAL_DARK_GREY, lw=1, alpha=0.5)
        plt.grid(True, alpha=0.3, axis='x', color=NEUTRAL_MEDIUM_GREY)
        plt.tight_layout()
        savefig("config_comparison.png")
        plt.show()

    # Plot 2: LR vs Performance (grouped by base vs DoPe+)
    if len(LR_GRID) > 1:
        plt.figure(figsize=(10, 5))

        # Group results by LR
        for is_dope in [False, True]:
            prefix = "DoPe+" if is_dope else ""
            lr_scores = {}
            for cfg_name, score in config_scores.items():
                if ("DoPe+" in cfg_name) != is_dope:
                    continue
                # Extract LR from name (e.g., "AdaMuon_lr0.01_wd0.1")
                for lr in LR_GRID:
                    if f"_lr{lr}_" in cfg_name:
                        if lr not in lr_scores:
                            lr_scores[lr] = []
                        lr_scores[lr].append(score)
                        break

            if lr_scores:
                lrs = sorted(lr_scores.keys())
                means = [np.mean(lr_scores[lr]) for lr in lrs]
                stds = [np.std(lr_scores[lr]) for lr in lrs] if any(len(lr_scores[lr]) > 1 for lr in lrs) else None
                label = f"{prefix}{base_name}" if prefix else base_name
                color = _get_method_color(label if not is_dope else f"DoPe+{base_name}")
                style = _get_method_style(label if not is_dope else f"DoPe+{base_name}")
                if stds:
                    plt.errorbar(lrs, means, yerr=stds, label=label, color=color,
                                 marker='o', capsize=3, **style)
                else:
                    plt.plot(lrs, means, label=label, color=color, marker='o', **style)

        plt.xscale('log')
        plt.xlabel("Learning Rate", color=NEUTRAL_DARK_GREY)
        plt.ylabel("Normalized Return (median)", color=NEUTRAL_DARK_GREY)
        plt.title(f"LR Sensitivity — {task_key}", color=NEUTRAL_DARK_GREY)
        plt.legend()
        plt.grid(True, alpha=0.3, color=NEUTRAL_MEDIUM_GREY)
        plt.tight_layout()
        savefig("lr_sensitivity.png")
        plt.show()

    # Plot 3: Per traj-budget comparison (best base vs best DoPe+)
    if base_scores and dope_scores:
        plt.figure(figsize=(8, 5))
        traj_budgets_sorted = sorted(set(r['traj_budget'] for r in all_results))

        for is_dope, best_cfg in [(False, best_base), (True, best_dope)]:
            traj_scores = []
            for tb in traj_budgets_sorted:
                tb_results = [r['reward_median'] for r in all_results
                              if r['traj_budget'] == tb and r['method'] == best_cfg]
                traj_scores.append(np.mean(tb_results) if tb_results else 0)

            label = best_cfg
            color = _get_method_color(f"DoPe+{base_name}" if is_dope else base_name)
            style = _get_method_style(f"DoPe+{base_name}" if is_dope else base_name)
            plt.plot(traj_budgets_sorted, traj_scores, label=label, color=color, marker='o', **style)

        plt.xlabel("Trajectory Budget", color=NEUTRAL_DARK_GREY)
        plt.ylabel("Normalized Return (median)", color=NEUTRAL_DARK_GREY)
        plt.title(f"Best Configs vs Trajectory Budget — {task_key}", color=NEUTRAL_DARK_GREY)
        plt.legend()
        plt.grid(True, alpha=0.3, color=NEUTRAL_MEDIUM_GREY)
        plt.tight_layout()
        savefig("traj_budget_comparison.png")
        plt.show()

    print(f"\n[Direct] Plots saved to {OUT_ROOT}")


def main():
    args = parse_args()
    if args.mode == "direct":
        run_direct(args)
        return
    if args.mode == "dfw_humanoid":
        run_dfw_humanoid_experiment(args)
        return
    if args.mode == "splus_lr_sweep":
        run_splus_lr_sweep(args)
        return

    if args.mode == "dfw_splus_sweep":
        run_dfw_splus_sweep(args)
        return
    set_seed_all(123)

    presets = build_presets()
    tasks_list = [t.strip().lower() for t in args.tasks.split(",") if t.strip()]

    # Build TASKS from presets unless single-run overrides are provided
    TASKS = []
    if args.env and args.expert and args.out_root:
        TASKS = [dict(ENV_NAME=args.env, EXPERT_PATH=args.expert, OUT_ROOT=args.out_root)]
    else:
        for key in tasks_list:
            if key not in presets:
                raise ValueError(f"Unknown preset '{key}'. Choose from: {list(presets.keys())}")
            TASKS.append(presets[key])

    MAX_T       = int(args.max_T)
    BATCH_SIZE  = int(args.batch_size)
    EPOCHS_TUNE = int(args.epochs_tune)
    EPOCHS_RUN  = int(args.epochs_run)

    TRAJ_BUDGETS = [int(x) for x in args.traj_budgets.split(",")]
    DATA_SEEDS   = [int(x) for x in args.data_seeds.split(",")]
    TUNE_SEED    = 202

    N_EVAL      = 50
    rng = np.random.default_rng(4242)
    EVAL_SEEDS  = rng.integers(0, 2**32, size=N_EVAL, dtype=np.uint32)

    SKIP_TUNING_IF_BEST_EXISTS = bool(args.skip_tuning_if_exists)
    FORCE_RELOAD_FROM          = args.force_reload_from

    for task in TASKS:
        ENV_NAME    = task['ENV_NAME']
        EXPERT_PATH = task['EXPERT_PATH']
        OUT_ROOT    = task['OUT_ROOT']

        # Probe dims
        trajs_probe = CollectTrajs(ENV_NAME, EXPERT_PATH, MAX_T, num_trajectories=5,
                                   noise_scale=0.0, prop_noised=0.0, deterministic=True, seed=777)
        loader_probe = TrajLoader(trajs_probe, chunk_len=1, batch_size=4, device=str(DEVICE))
        x0, y0 = next(iter(loader_probe))
        od, ad = x0.shape[1], y0.shape[1]

        def make_model_main():
            return ResidualMLP([od, 512, 512, 512, 512], ad, activation=nn.GELU, use_layernorm=True)

        # modest tuner grids
        tuner_grids: List[TuneCfg] = []

        if MUON_AVAILABLE:
            tuner_grids.append(TuneCfg("Muon", "muon", False, grid(
                muon_hidden_lr=[0.01, 0.02],
                muon_aux_lr=[3e-4, 1e-3],
                muon_aux_betas=[(0.9, 0.95)],
                muon_wd=[0.005, 0.01],
            )))
            tuner_grids.append(TuneCfg("DoPe+Muon", "muon", True, grid(
                muon_hidden_lr=[0.01, 0.02],
                muon_aux_lr=[3e-4, 1e-3],
                muon_aux_betas=[(0.9, 0.95)],
                muon_wd=[0.005, 0.01],
                pc_damping=[1e-5, 1e-4, 1e-3],
            )))

        tuner_grids.append(TuneCfg("Signum", "signum", False, grid(
            lr=[3e-4, 1e-3, 3e-3],
            wd=[0.0],
            momentum=[0.9],
        )))
        tuner_grids.append(TuneCfg("DoPe+Signum", "signum", True, grid(
            lr=[1e-4, 3e-4, 1e-3],
            wd=[0.0],
            momentum=[0.9],
            pc_damping=[1e-5, 1e-4, 1e-3],
        )))

        tuner_grids.append(TuneCfg("AdamW", "adamw", False, grid(
            lr=[3e-4, 1e-3, 3e-3],
            wd=[0.0, 0.01],
            adam_betas=[(0.9, 0.999)],
        )))
        tuner_grids.append(TuneCfg("DoPe+AdamW", "adamw", True, grid(
            lr=[1e-4, 3e-4, 1e-3],
            wd=[0.0, 0.01],
            pc_damping=[3e-4, 1e-3, 3e-3],
            # Enable preconditioner EMA with scaled Adam betas
            pc_use_ema=[True],
            pc_ema_betas=[(0.5, 0.5), (0.8, 0.8), (0.9, 0.9), (0.95, 0.95)],  # Sweep curvature EMA
            adam_scale_ema_for_precond=[True],
            desired_adam_betas=[(0.95, 0.95)],  # Desired effective beta1=0.95, beta2=0.95
        )))

        tuner_grids.append(TuneCfg("AdaMuon", "adamuon", False, grid(
            lr=[1e-3, 3e-3, 1e-2],
            wd=[0.01, 0.1],
            use_scheduler=[False],
        )))
        tuner_grids.append(TuneCfg("DoPe+AdaMuon", "adamuon", True, grid(
            lr=[1e-3, 3e-3, 1e-2],
            wd=[0.01, 0.1],
            pc_damping=[1e-4, 1e-3, 1e-2],
            use_scheduler=[False],
        )))

        os.makedirs(OUT_ROOT, exist_ok=True)

        # ===== Outer sweep over trajectory budgets =====
        for NUM_TRAJ in tqdm(TRAJ_BUDGETS, desc=f"[{ENV_NAME}] Trajectory budget sweep"):
            OUT_DIR = os.path.join(OUT_ROOT, f"traj_{NUM_TRAJ}")
            os.makedirs(OUT_DIR, exist_ok=True)
            set_fig_dir(OUT_DIR)

            tune_csv       = os.path.join(OUT_DIR, "tuned_hparams.csv")
            best_table_csv = os.path.join(OUT_DIR, "best_hparams_summary.csv")
            best_json      = _best_json_path(OUT_DIR)

            tuned_settings: Dict[str, Dict] = {}
            best_rows_for_table = []
            from datetime import datetime
            best_dict_for_json = {"timestamp": datetime.now().isoformat(), "env": ENV_NAME, "num_traj": int(NUM_TRAJ)}

            # === Maybe RELOAD tuned hyperparams and skip tuning
            reloaded = None
            if FORCE_RELOAD_FROM is not None:
                reloaded = maybe_reload_tuned(os.path.join(FORCE_RELOAD_FROM, f"traj_{NUM_TRAJ}"))
            elif SKIP_TUNING_IF_BEST_EXISTS:
                reloaded = maybe_reload_tuned(OUT_DIR)

            if reloaded is not None:
                print(f"[traj={NUM_TRAJ}] Reloading tuned hyperparams and skipping tuning.")
                for tuner in tuner_grids:
                    if tuner.method not in reloaded:
                        continue
                    hp = reloaded[tuner.method]['hp']
                    base_opt = tuner.base_opt
                    # Switch to adamuon if requested
                    if args.use_adamuon and base_opt == "splus":
                        base_opt = "adamuon"
                    cfg = cfg_from_hp(tuner.method, hp, base_opt, tuner.use_right, od, ad)
                    # Force SPlus/AdaMuon overrides
                    if args.splus_lr is not None and base_opt in ("splus", "adamuon"):
                        cfg = override_lr(cfg, args.splus_lr)
                    if args.splus_wd is not None and base_opt in ("splus", "adamuon"):
                        cfg = override_wd(cfg, args.splus_wd)
                    if args.splus_damping is not None and tuner.use_right:
                        cfg = override_damping(cfg, args.splus_damping)
                    if args.pc_apply_mode and tuner.use_right:
                        cfg = override_pc_apply_mode(cfg, args.pc_apply_mode)
                    tuned_settings[tuner.method] = dict(cfg=cfg, losses=None, hp=hp)
                    best_rows_for_table.append({"method": tuner.method, **{k: hp.get(k, "") for k in sorted(hp.keys())},
                                                "median": "", "mean": "", "p10": "", "p90": ""})
                    best_dict_for_json[tuner.method] = {"hparams": hp, "cfg_string": str(cfg), "metrics": {}}
                with open(best_table_csv, "w", newline="") as f_best:
                    cols = sorted({k for r in best_rows_for_table for k in r.keys() if k not in ("method","median","mean","p10","p90")})
                    w_best = csv.DictWriter(f_best, fieldnames=["method", *cols, "median", "mean", "p10", "p90"])
                    w_best.writeheader()
                    for r in best_rows_for_table: w_best.writerow(r)
                with open(best_json, "w") as jf: json.dump(best_dict_for_json, jf, indent=2)

            else:
                # === Run tuning
                with open(tune_csv, "w", newline="") as f_all:
                    w_all = None
                    for tuner in tuner_grids:
                        print(f"\n=== [traj={NUM_TRAJ}] Autotuning {tuner.method} ===")
                        tune_eval_rng = np.random.default_rng(101)
                        tune_eval = tune_eval_rng.integers(0, 2**32, size=20, dtype=np.uint32)

                        best_cfg, best_losses, best_curves, rows, best_hp = autotune(
                            ENV_NAME, EXPERT_PATH, od, ad, make_model_main, tuner,
                            TUNE_SEED, EPOCHS_TUNE, MAX_T, tune_eval,
                            num_traj=NUM_TRAJ, batch_size=BATCH_SIZE, device=DEVICE
                        )
                        # Apply CLI overrides
                        if args.use_adamuon and tuner.base_opt == "splus":
                            best_cfg = override_opt(best_cfg, "adamuon")
                        if args.splus_lr is not None and tuner.base_opt in ("splus", "adamuon"):
                            best_cfg = override_lr(best_cfg, args.splus_lr)
                        if args.splus_wd is not None and tuner.base_opt in ("splus", "adamuon"):
                            best_cfg = override_wd(best_cfg, args.splus_wd)
                        if args.splus_damping is not None and tuner.use_right:
                            best_cfg = override_damping(best_cfg, args.splus_damping)
                        if args.pc_apply_mode and tuner.use_right:
                            best_cfg = override_pc_apply_mode(best_cfg, args.pc_apply_mode)
                        tuned_settings[tuner.method] = dict(cfg=best_cfg, losses=best_losses, hp=best_hp)

                        if w_all is None:
                            keys = set()
                            for r in rows: keys.update(r['hp'].keys())
                            fieldnames = ["method", *sorted(list(keys)), "median", "mean", "p10", "p90"]
                            w_all = csv.DictWriter(f_all, fieldnames=fieldnames); w_all.writeheader()
                        for r in rows:
                            row = dict(method=tuner.method, **{k: r['hp'].get(k, "") for k in w_all.fieldnames if k not in ("method","median","mean","p10","p90")})
                            row.update({k: r[k] for k in ("median","mean","p10","p90")})
                            w_all.writerow(row)

                        stats = final_norm_stats(
                            compute_expert_curves(ENV_NAME, EXPERT_PATH, MAX_T, tune_eval),
                            best_curves
                        )
                        best_rows_for_table.append({
                            "method": tuner.method,
                            **{k: best_hp.get(k, "") for k in sorted(best_hp.keys())},
                            "median": stats["median"], "mean": stats["mean"],
                            "p10": stats["p10"], "p90": stats["p90"]
                        })
                        best_dict_for_json[tuner.method] = {
                            "hparams": best_hp,
                            "cfg_string": str(best_cfg),
                            "metrics": {k: v for k, v in stats.items() if k != "_raw"}
                        }

                all_hp_cols = sorted({k for r in best_rows_for_table for k in r.keys() if k not in ("method","median","mean","p10","p90")})
                with open(best_table_csv, "w", newline="") as f_best:
                    w_best = csv.DictWriter(f_best, fieldnames=["method", *all_hp_cols, "median", "mean", "p10", "p90"])
                    w_best.writeheader()
                    for r in best_rows_for_table:
                        row = {"method": r["method"], **{k: r.get(k, "") for k in all_hp_cols},
                               "median": r["median"], "mean": r["mean"], "p10": r["p10"], "p90": r["p90"]}
                        w_best.writerow(row)
                with open(best_json, "w") as jf:
                    json.dump(best_dict_for_json, jf, indent=2)

            print("\nBest hyperparameters per method (traj={}):".format(NUM_TRAJ))
            for m, pack in tuned_settings.items():
                print(f"  {m}: {pack['hp']}")

            # --- Main runs across dataset seeds with tuned settings for this budget ---
            if args.only_splus_pair:
                keep = {"SPlus", "DoPe+SPlus"}
                tuned_settings = {k: v for k, v in tuned_settings.items() if k in keep}

            results_multi: Dict[str, Dict] = {}
            expert_cur = compute_expert_curves(ENV_NAME, EXPERT_PATH, MAX_T, EVAL_SEEDS)
            t = np.arange(expert_cur.shape[1])

            agg_csv = os.path.join(OUT_DIR, "multi_seed_results.csv")
            # pooled_raw_rewards: method -> list of per-trajectory normalized rewards (across all seeds)
            pooled_raw_rewards: Dict[str, list] = {}

            with open(agg_csv, "w", newline="") as f:
                fieldnames = [
                    "method", "seed",
                    "final_norm_median", "final_norm_mean", "final_norm_p10", "final_norm_p90",
                    "final_train_loss", "final_val_loss",
                ]
                w = csv.DictWriter(f, fieldnames=fieldnames); w.writeheader()

                for method, pack in tuned_settings.items():
                    cfg = pack["cfg"]
                    print(f"\n=== [traj={NUM_TRAJ}] {method} — running {len(DATA_SEEDS)} seeds (E={EPOCHS_RUN}) ===")
                    per_seed_curves = []
                    per_seed_losses = []
                    per_seed_val_losses = []
                    pooled_raw_rewards[method] = []

                    for s in DATA_SEEDS:
                        set_seed_all(int(s))

                        trajs = CollectTrajs(ENV_NAME, EXPERT_PATH, MAX_T, int(NUM_TRAJ),
                                             noise_scale=0.0, prop_noised=0.0, deterministic=True, seed=int(s))
                        loader = TrajLoader(trajs, chunk_len=1, batch_size=BATCH_SIZE, device=str(DEVICE))
                        val_loader = build_val_loader(ENV_NAME, EXPERT_PATH, MAX_T,
                                                      num_traj=min(5, max(1, NUM_TRAJ//3)),
                                                      seed=int(s)+999, batch_size=BATCH_SIZE, device=DEVICE)

                        model = make_model_main().to(DEVICE)
                        out   = train_bc(model, loader, cfg, epochs=EPOCHS_RUN, device=DEVICE, val_loader=val_loader)
                        ema = out.get("ema", None)
                        curves = compute_method_curves(ENV_NAME, EXPERT_PATH, model, MAX_T, EVAL_SEEDS, chunk_len=1, ema=ema)

                        per_seed_losses.append(out["losses"])
                        per_seed_val_losses.append(out.get("val_losses", []))
                        per_seed_curves.append(curves)

                        # --- Per-seed CSV: train & val (per epoch)
                        per_seed_csv = os.path.join(OUT_DIR, f"{method.replace('+','_')}_seed{s}_losses.csv")
                        with open(per_seed_csv, "w", newline="") as fseed:
                            fieldnames_seed = ["epoch", "train_loss", "val_loss", "lr"]
                            wseed = csv.DictWriter(fseed, fieldnames=fieldnames_seed); wseed.writeheader()
                            Tn = len(out["losses"])
                            for e in range(Tn):
                                lr_e = out.get("lrs", [None]*Tn)[e] if out.get("lrs") else None
                                val_e = out.get("val_losses", [None]*Tn)[e] if out.get("val_losses") else None
                                wseed.writerow({"epoch": e+1, "train_loss": out["losses"][e], "val_loss": val_e, "lr": lr_e})

                        stats = final_norm_stats(expert_cur, curves)
                        # Accumulate raw per-trajectory rewards for bootstrapping
                        pooled_raw_rewards[method].extend(stats["_raw"].tolist())

                        final_train_loss = float(out["losses"][-1]) if out["losses"] else float("nan")
                        final_val_loss = float(out["val_losses"][-1]) if out.get("val_losses") else float("nan")
                        w.writerow({
                            "method": method, "seed": int(s),
                            "final_norm_median": stats["median"], "final_norm_mean": stats["mean"],
                            "final_norm_p10": stats["p10"], "final_norm_p90": stats["p90"],
                            "final_train_loss": final_train_loss, "final_val_loss": final_val_loss,
                        })

                    results_multi[method] = dict(
                        losses=per_seed_losses,
                        val_losses=per_seed_val_losses,
                        curves=np.stack(per_seed_curves, axis=0)
                    )
            print(f"[saved] {agg_csv}")

            # ===== Save raw per-trajectory normalized rewards to disk =====
            # Layout: one key per (method, seed) e.g. "AdamW__seed1"
            # Shape per key: (n_eval_seeds,) — one normalized reward per eval rollout
            # Also saves pooled arrays "AdamW__pooled" for convenience
            raw_npz_path = os.path.join(OUT_DIR, "raw_rewards.npz")
            raw_npz_dict = {}
            for method, pack in results_multi.items():
                safe_method = method.replace("+", "_").replace(" ", "_")
                for si, s in enumerate(DATA_SEEDS):
                    if si < len(pack["curves"]):
                        seed_curves = pack["curves"][si]  # shape (n_eval, T)
                        seed_stats  = final_norm_stats(expert_cur, seed_curves)
                        key = f"{safe_method}__seed{s}"
                        raw_npz_dict[key] = seed_stats["_raw"].astype(np.float32)
                # Pooled across all data seeds for this method
                pooled = np.array(pooled_raw_rewards[method], dtype=np.float32)
                raw_npz_dict[f"{safe_method}__pooled"] = pooled
            np.savez(raw_npz_path, **raw_npz_dict)
            print(f"[saved] {raw_npz_path}  (keys: {list(raw_npz_dict.keys())})")

            # ===== Bootstrap reward stats (pooled across all data seeds) =====
            boot_csv = os.path.join(OUT_DIR, "bootstrap_reward_results.csv")
            with open(boot_csv, "w", newline="") as f:
                boot_fieldnames = [
                    "method", "n_pooled",
                    "boot_p10", "boot_p50", "boot_p90",
                    "boot_mean", "boot_std",
                    "mean_final_train_loss", "mean_final_val_loss",
                ]
                wb = csv.DictWriter(f, fieldnames=boot_fieldnames); wb.writeheader()
                for method, raw_list in pooled_raw_rewards.items():
                    raw_arr = np.array(raw_list, dtype=np.float64)
                    bstats = bootstrap_reward_stats(raw_arr)
                    pack = results_multi[method]
                    mean_train = float(np.mean([ls[-1] for ls in pack["losses"] if ls]))
                    mean_val   = float(np.mean([ls[-1] for ls in pack["val_losses"] if ls]))
                    wb.writerow({
                        "method": method,
                        "n_pooled": bstats["n_pooled"],
                        "boot_p10": bstats["boot_p10"],
                        "boot_p50": bstats["boot_p50"],
                        "boot_p90": bstats["boot_p90"],
                        "boot_mean": bstats["boot_mean"],
                        "boot_std": bstats["boot_std"],
                        "mean_final_train_loss": mean_train,
                        "mean_final_val_loss": mean_val,
                    })
                    print(
                        f"[bootstrap | traj={NUM_TRAJ}] {method}: "
                        f"p10={bstats['boot_p10']:.3f}  p50={bstats['boot_p50']:.3f}  "
                        f"p90={bstats['boot_p90']:.3f}  n={bstats['n_pooled']}"
                    )
            print(f"[saved] {boot_csv}")

            # ===== Save plot data to CSV for reproducibility =====
            plot_data_csv = os.path.join(OUT_DIR, f"plot_data_traj{NUM_TRAJ}.csv")
            per_run_rows_for_csv = []
            aggregated_rows_for_csv = []

            for method, pack in results_multi.items():
                stacked = pack["curves"].reshape(-1, pack["curves"].shape[-1])
                stats = final_norm_stats(expert_cur, stacked)
                bstats = bootstrap_reward_stats(stats["_raw"])
                aggregated_rows_for_csv.append({
                    "method": method,
                    "median": stats["median"],
                    "mean": stats["mean"],
                    "p10": stats["p10"],
                    "p90": stats["p90"],
                    "boot_p10": bstats["boot_p10"],
                    "boot_p50": bstats["boot_p50"],
                    "boot_p90": bstats["boot_p90"],
                    "boot_mean": bstats["boot_mean"],
                    "boot_std": bstats["boot_std"],
                    "n_pooled": bstats["n_pooled"],
                })
                # Per-seed data
                for si, seed in enumerate(DATA_SEEDS):
                    per_run_rows_for_csv.append({
                        "variant": method,
                        "data_seed": int(seed),
                        "train_losses": pack["losses"][si] if si < len(pack["losses"]) else [],
                        "val_losses": pack["val_losses"][si] if si < len(pack["val_losses"]) else [],
                    })

            # Save to CSV
            _save_plot_data_csv(plot_data_csv, per_run_rows_for_csv, aggregated_rows_for_csv)

            # ===== Helper to plot a method group =====
            def plot_group_losses(methods_in_group: List[str], group_name: str, loss_type: str):
                """Plot training or validation loss for a group of methods."""
                plt.figure(figsize=(8, 4))
                has_data = False
                for method in methods_in_group:
                    if method not in results_multi:
                        continue
                    pack = results_multi[method]
                    if loss_type == "train":
                        seqs = pack["losses"]
                    else:
                        seqs = pack.get("val_losses", [])
                    if not seqs:
                        continue
                    lens = [len(x) for x in seqs]
                    Lmax = max(lens)
                    arr = np.full((len(seqs), Lmax), np.nan)
                    for j, seq in enumerate(seqs):
                        arr[j, :len(seq)] = seq
                    med = np.nanmedian(arr, axis=0)
                    color = _get_method_color(method)
                    style = _get_method_style(method)
                    plt.plot(med, label=method, color=color, **style)
                    has_data = True
                if not has_data:
                    plt.close()
                    return
                loss_label = "Train MSE" if loss_type == "train" else "Val MSE"
                plt.xlabel("Epoch", color=NEUTRAL_DARK_GREY)
                plt.ylabel(loss_label, color=NEUTRAL_DARK_GREY)
                plt.yscale("log")
                plt.title(f"{group_name}: {loss_label} (median) — traj={NUM_TRAJ}", color=NEUTRAL_DARK_GREY)
                plt.grid(True, alpha=0.3, color=NEUTRAL_MEDIUM_GREY)
                plt.legend(loc="upper right")
                plt.tight_layout()
                safe_name = group_name.replace(" ", "_").replace("-", "_")
                savefig(f"{loss_type}_loss_{safe_name}_traj{NUM_TRAJ}.png")
                plt.show()

            def plot_group_returns(methods_in_group: List[str], group_name: str, normalized: bool):
                """Plot unnormalized or normalized returns for a group of methods."""
                plt.figure(figsize=(8, 4))
                has_data = False
                # Expert curve
                if not normalized:
                    ex_med, ex_p10, ex_p90 = timewise_q10_q50_q90(expert_cur)
                    plt.plot(t, ex_med, '--', color=NEUTRAL_DARK_GREY, label='Expert', linewidth=1.5)
                    plt.fill_between(t, ex_p10, ex_p90, color=NEUTRAL_MEDIUM_GREY, alpha=0.15)
                for method in methods_in_group:
                    if method not in results_multi:
                        continue
                    pack = results_multi[method]
                    stacked = pack["curves"].reshape(-1, pack["curves"].shape[-1])
                    color = _get_method_color(method)
                    style = _get_method_style(method)
                    if normalized:
                        med, p10, p90 = paired_normalized_curves(expert_cur, stacked)
                    else:
                        med, p10, p90 = timewise_q10_q50_q90(stacked)
                    plt.plot(t, med, label=method, color=color, **style)
                    plt.fill_between(t, p10, p90, color=color, alpha=0.15)
                    has_data = True
                if not has_data:
                    plt.close()
                    return
                if normalized:
                    plt.axhline(1.0, ls='--', color=NEUTRAL_DARK_GREY, lw=1, label='Expert = 1')
                    plt.ylim(0, 1.1)
                    ylabel = "Normalized cumulative reward"
                    title_prefix = "Normalized"
                else:
                    ylabel = "Cumulative reward"
                    title_prefix = "Unnormalized"
                plt.xlabel("Timestep", color=NEUTRAL_DARK_GREY)
                plt.ylabel(ylabel, color=NEUTRAL_DARK_GREY)
                plt.title(f"{group_name}: {title_prefix} return (median ± 10–90%) — traj={NUM_TRAJ}", color=NEUTRAL_DARK_GREY)
                plt.grid(True, alpha=0.3, color=NEUTRAL_MEDIUM_GREY)
                plt.legend(loc="lower right")
                plt.tight_layout()
                safe_name = group_name.replace(" ", "_").replace("-", "_")
                norm_str = "normalized" if normalized else "unnormalized"
                savefig(f"{norm_str}_returns_{safe_name}_traj{NUM_TRAJ}.png")
                plt.show()

            # ===== Create grouped plots =====
            available_methods = set(results_multi.keys())

            for group_name, group_methods in METHOD_GROUPS.items():
                active_methods = [m for m in group_methods if m in available_methods]
                if not active_methods:
                    continue
                print(f"\n--- Plotting {group_name} group ({len(active_methods)} methods) ---")
                plot_group_losses(active_methods, group_name, "train")
                plot_group_losses(active_methods, group_name, "val")
                plot_group_returns(active_methods, group_name, normalized=False)
                plot_group_returns(active_methods, group_name, normalized=True)

            # ===== Combined overview plots (all methods) =====
            print("\n--- Plotting combined overview (all methods) ---")
            all_methods = list(results_multi.keys())

            # Combined training loss
            plt.figure(figsize=(10, 5))
            for method in all_methods:
                pack = results_multi[method]
                lens = [len(x) for x in pack["losses"]]
                Lmax = max(lens)
                arr = np.full((len(pack["losses"]), Lmax), np.nan)
                for j, seq in enumerate(pack["losses"]):
                    arr[j, :len(seq)] = seq
                med = np.nanmedian(arr, axis=0)
                color = _get_method_color(method)
                style = _get_method_style(method)
                plt.plot(med, label=method, color=color, **style)
            plt.xlabel("Epoch", color=NEUTRAL_DARK_GREY)
            plt.ylabel("Train MSE", color=NEUTRAL_DARK_GREY)
            plt.yscale("log")
            plt.title(f"All Methods: Training Loss — traj={NUM_TRAJ} — {ENV_NAME}", color=NEUTRAL_DARK_GREY)
            plt.grid(True, alpha=0.3, color=NEUTRAL_MEDIUM_GREY)
            plt.legend(loc="upper right", fontsize=8, ncol=2)
            plt.tight_layout()
            savefig(f"train_loss_all_traj{NUM_TRAJ}.png")
            plt.show()

            # Combined normalized returns
            plt.figure(figsize=(10, 5))
            for method in all_methods:
                pack = results_multi[method]
                stacked = pack["curves"].reshape(-1, pack["curves"].shape[-1])
                med, p10, p90 = paired_normalized_curves(expert_cur, stacked)
                color = _get_method_color(method)
                style = _get_method_style(method)
                plt.plot(t, med, label=method, color=color, **style)
                plt.fill_between(t, p10, p90, color=color, alpha=0.1)
            plt.axhline(1.0, ls='--', color=NEUTRAL_DARK_GREY, lw=1, label='Expert = 1')
            plt.ylim(0, 1.1)
            plt.xlabel("Timestep", color=NEUTRAL_DARK_GREY)
            plt.ylabel("Normalized cumulative reward", color=NEUTRAL_DARK_GREY)
            plt.title(f"All Methods: Normalized Return — traj={NUM_TRAJ} — {ENV_NAME}", color=NEUTRAL_DARK_GREY)
            plt.grid(True, alpha=0.3, color=NEUTRAL_MEDIUM_GREY)
            plt.legend(loc="lower right", fontsize=8, ncol=2)
            plt.tight_layout()
            savefig(f"normalized_returns_all_traj{NUM_TRAJ}.png")
            plt.show()

            # --- Final summary ---
            print(f"\nFinal normalized return (paired) — averaged over dataset seeds (traj={NUM_TRAJ}, env={ENV_NAME}):")
            for method, pack in results_multi.items():
                stacked = pack["curves"].reshape(-1, pack["curves"].shape[-1])
                stats = final_norm_stats(expert_cur, stacked)
                print(f"  {method:18s} median={stats['median']:.3f}  mean={stats['mean']:.3f}  "
                      f"[p10={stats['p10']:.3f}, p90={stats['p90']:.3f}]")

if __name__ == "__main__":
    main()
