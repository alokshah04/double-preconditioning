"""
Right preconditioner optimizer wrapper with Conv2d support.

Merges the efficient Linear-only implementation with Conv2d support from reduce-SUA.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Optimizer
from typing import Optional, Tuple, Iterable, List
from contextlib import contextmanager
import torch.distributed as dist
import logging

try:
    from transformers.pytorch_utils import Conv1D as HFConv1D
except Exception:  # pragma: no cover - transformers is a hard dependency in runtime
    HFConv1D = None


logger = logging.getLogger("ebd")


def _ddp_on() -> bool:
    if not (dist.is_available() and dist.is_initialized()):
        return False
    try:
        return dist.get_world_size() > 1
    except Exception:
        return True


def _rank0():
    return (not _ddp_on()) or dist.get_rank() == 0


def log_once(msg: str):
    if not _rank0():
        return
    logging.warning(msg)


def _allreduce_sum_(t: torch.Tensor):
    if _ddp_on():
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t


_PC_CAPTURE_ENABLED = True


@contextmanager
def pc_capture_disabled():
    global _PC_CAPTURE_ENABLED
    old = _PC_CAPTURE_ENABLED
    _PC_CAPTURE_ENABLED = False
    try:
        yield
    finally:
        _PC_CAPTURE_ENABLED = old


def _symmetrize(M: torch.Tensor) -> torch.Tensor:
    return 0.5 * (M + M.t())


def _safe_cholesky_solve(
    A: torch.Tensor, B: torch.Tensor, jitter, max_backoff: int
):
    """
    Solve A X = B using Cholesky with jitter backoff.
    Returns: (X, used_jitter, is_fallback)
    """
    if not torch.is_tensor(jitter):
        cur_jitter = torch.tensor(jitter, device=A.device, dtype=A.dtype)
    else:
        cur_jitter = jitter.to(device=A.device, dtype=A.dtype)

    A.diagonal().add_(cur_jitter)
    for attempt in range(max_backoff + 1):
        if hasattr(torch.linalg, "cholesky_ex"):
            try:
                L, info = torch.linalg.cholesky_ex(A, upper=False, check_errors=False)
            except TypeError:
                L, info = torch.linalg.cholesky_ex(A, upper=False)
            ok = int(info) == 0
        else:
            ok = False
            try:
                L = torch.linalg.cholesky(A, upper=False)
                ok = True
            except RuntimeError:
                ok = False

        if ok:
            Y = torch.linalg.solve_triangular(L, B, upper=False, left=True)
            X = torch.linalg.solve_triangular(
                L.transpose(-1, -2), Y, upper=True, left=True
            )
            return X, cur_jitter, False
        if attempt == max_backoff:
            break
        new_jitter = torch.maximum(cur_jitter * 10.0, cur_jitter.new_tensor(1e-12))
        A.diagonal().add_(new_jitter - cur_jitter)
        cur_jitter = new_jitter

    return None, cur_jitter, True


def _safe_cholesky_solve_batched(
    A: torch.Tensor, B: torch.Tensor, jitter, max_backoff: int
):
    """
    Batched variant of _safe_cholesky_solve.
    """
    if not torch.is_tensor(jitter):
        cur_jitter = torch.tensor(jitter, device=A.device, dtype=A.dtype)
    else:
        cur_jitter = jitter.to(device=A.device, dtype=A.dtype)

    diag = A.diagonal(dim1=-2, dim2=-1)
    diag.add_(cur_jitter)

    for attempt in range(max_backoff + 1):
        if hasattr(torch.linalg, "cholesky_ex"):
            try:
                L, info = torch.linalg.cholesky_ex(A, upper=False, check_errors=False)
            except TypeError:
                L, info = torch.linalg.cholesky_ex(A, upper=False)
            ok = bool((info == 0).all())
        else:
            ok = False
            try:
                L = torch.linalg.cholesky(A, upper=False)
                ok = True
            except RuntimeError:
                ok = False

        if ok:
            Y = torch.linalg.solve_triangular(L, B, upper=False, left=True)
            X = torch.linalg.solve_triangular(
                L.transpose(-1, -2), Y, upper=True, left=True
            )
            return X, cur_jitter, False
        if attempt == max_backoff:
            break
        new_jitter = torch.maximum(cur_jitter * 10.0, cur_jitter.new_tensor(1e-12))
        diag.add_(new_jitter - cur_jitter)
        cur_jitter = new_jitter

    return None, cur_jitter, True


def _safe_cholesky_solve_blockdiag_layers(
    A: torch.Tensor, B: torch.Tensor, jitter, max_backoff: int
) -> Tuple[Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
    """
    Like _safe_cholesky_solve_batched, but expects:
      - A: [L, nb, n, n]
      - B: [L, nb, n, k]
    Returns: (X, used_jitter[L], fallback_mask[L])
    """
    if A.ndim != 4 or B.ndim != 4:
        raise ValueError(f"Expected A,B to be 4D [L,nb,n,n]/[L,nb,n,k], got {A.shape} / {B.shape}")
    L = int(A.shape[0])

    if not torch.is_tensor(jitter):
        cur_jitter = torch.full((L,), float(jitter), device=A.device, dtype=A.dtype)
    else:
        cur_jitter = jitter.to(device=A.device, dtype=A.dtype)
        if cur_jitter.ndim == 0:
            cur_jitter = cur_jitter.expand((L,))
        else:
            cur_jitter = cur_jitter.reshape((L,))

    diag = A.diagonal(dim1=-2, dim2=-1)
    diag.add_(cur_jitter.view(L, 1, 1))

    last_L = None
    last_info = None
    for attempt in range(max_backoff + 1):
        if hasattr(torch.linalg, "cholesky_ex"):
            try:
                last_L, last_info = torch.linalg.cholesky_ex(
                    A, upper=False, check_errors=False
                )
            except TypeError:
                last_L, last_info = torch.linalg.cholesky_ex(A, upper=False)
        else:
            try:
                last_L = torch.linalg.cholesky(A, upper=False)
                last_info = torch.zeros(
                    (L, int(A.shape[1])), device=A.device, dtype=torch.int32
                )
            except RuntimeError:
                last_L = None
                last_info = torch.ones(
                    (L, int(A.shape[1])), device=A.device, dtype=torch.int32
                )

        assert last_info is not None
        ok_layer = (last_info == 0).all(dim=1)
        if bool(ok_layer.all()):
            Y = torch.linalg.solve_triangular(last_L, B, upper=False, left=True)
            X = torch.linalg.solve_triangular(
                last_L.transpose(-1, -2), Y, upper=True, left=True
            )
            return X, cur_jitter, ok_layer.new_zeros((L,))

        if attempt == max_backoff:
            break

        failed = ~ok_layer
        new_jitter = torch.maximum(cur_jitter * 10.0, cur_jitter.new_tensor(1e-12))
        delta = new_jitter - cur_jitter
        delta = torch.where(failed, delta, torch.zeros_like(delta))
        diag.add_(delta.view(L, 1, 1))
        cur_jitter = torch.where(failed, new_jitter, cur_jitter)

    assert last_L is not None and last_info is not None
    ok_layer = (last_info == 0).all(dim=1)
    fallback = ~ok_layer
    if bool(ok_layer.any()):
        idx = ok_layer.nonzero(as_tuple=False).squeeze(1)
        L_ok = last_L.index_select(0, idx)
        B_ok = B.index_select(0, idx)
        Y_ok = torch.linalg.solve_triangular(L_ok, B_ok, upper=False, left=True)
        X_ok = torch.linalg.solve_triangular(
            L_ok.transpose(-1, -2), Y_ok, upper=True, left=True
        )
        X = torch.zeros_like(B)
        X.index_copy_(0, idx, X_ok)
        return X, cur_jitter, fallback

    return None, cur_jitter, fallback


# ---------------------- Conv2d stats helpers (REDUCE-SUA) ----------------------
@torch.no_grad()
def _conv2d_cin_xtx_blocks_reduce_sua(
    x: torch.Tensor,
    conv: nn.Conv2d,
    *,
    stat_dtype: torch.dtype,
) -> Tuple[List[torch.Tensor], torch.Tensor]:
    """
    REDUCE-SUA (channel-only / I⊗C approximation):
      A ≈ I_{kH*kW} ⊗ C, where C = E[a a^T] over channels only.
    Avoids unfold entirely and produces Cin_g x Cin_g blocks.

    Returns:
      XtX_cin_blocks: list of [Cin_g, Cin_g] (len=groups)
      N: 0-d tensor (float32) = number of spatial positions = B*(H*W)
    """
    if x.ndim != 4:
        raise ValueError(f"Conv2d expects 4D input, got {x.shape}")

    B, Cin, H, W = x.shape
    g = conv.groups
    if Cin % g != 0:
        raise ValueError(f"Input Cin={Cin} not divisible by groups={g}")

    Cin_g = Cin // g
    xw = x.to(stat_dtype)

    # Flatten spatial: [B, Cin, L]
    L = H * W
    X = xw.reshape(B, Cin, L)
    N = torch.tensor(B * L, device=x.device, dtype=torch.float32)

    if g == 1:
        XtX = torch.bmm(X, X.transpose(1, 2)).sum(dim=0)  # [Cin, Cin]
        return [XtX], N

    # Grouped: [B, g, Cin_g, L]
    Xg = X.view(B, g, Cin_g, L)
    blocks: List[torch.Tensor] = []
    for gg in range(g):
        Xgg = Xg[:, gg]  # [B, Cin_g, L]
        XtXg = torch.bmm(Xgg, Xgg.transpose(1, 2)).sum(dim=0)  # [Cin_g, Cin_g]
        blocks.append(XtXg)
    return blocks, N


def _get_parent_module(root: nn.Module, name: str) -> Tuple[nn.Module, str]:
    """
    Returns (parent_module, attr_name) such that:
      getattr(parent_module, attr_name) is the module named `name` under `root`.
    """
    if not name:
        raise ValueError("Expected non-empty module name")
    parts = name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    return parent, parts[-1]


# ---------------------- PrecondLinear (unchanged from original) ----------------------
class _PrecondLinear(nn.Linear):
    """
    nn.Linear that accumulates right-preconditioner stats in-module (compile-friendly).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        device=None,
        dtype=None,
        stats_dtype: torch.dtype = torch.float32,
        approx_mode: str = "auto",
        block_size: int = 128,
        layer_name: str = "",
    ):
        super().__init__(
            int(in_features),
            int(out_features),
            bias=bool(bias),
            device=device,
            dtype=dtype,
        )
        self._pc_name = str(layer_name)
        self._pc_stats_dtype = stats_dtype
        self._pc_approx_mode = str(approx_mode).lower()
        self._pc_block_size = int(block_size)

        mode = self._pc_approx_mode
        if mode == "auto":
            mode = "blockdiag" if self.weight.is_cuda else "full"

        D = int(self.in_features)
        B = int(self._pc_block_size)
        if mode == "diag":
            self._pc_kind = 1
            xtx_shape = (D,)
            self._pc_Dp = D
            self._pc_nb = 0
        elif (mode == "blockdiag") and (B > 0) and (D > B):
            self._pc_kind = 3
            Dp = ((D + B - 1) // B) * B
            nb = Dp // B
            xtx_shape = (nb, B, B)
            self._pc_Dp = int(Dp)
            self._pc_nb = int(nb)
        else:
            self._pc_kind = 2
            xtx_shape = (D, D)
            self._pc_Dp = D
            self._pc_nb = 0

        self.register_buffer(
            "_pc_xtx_sum",
            torch.zeros(xtx_shape, device=self.weight.device, dtype=self._pc_stats_dtype),
            persistent=False,
        )
        self.register_buffer(
            "_pc_n_sum",
            torch.zeros((1,), device=self.weight.device, dtype=torch.float32),
            persistent=False,
        )

    @classmethod
    def from_linear(
        cls,
        lin: nn.Linear,
        *,
        stats_dtype: torch.dtype,
        approx_mode: str,
        block_size: int,
        layer_name: str,
    ) -> "_PrecondLinear":
        new = cls(
            lin.in_features,
            lin.out_features,
            bias=(lin.bias is not None),
            device=lin.weight.device,
            dtype=lin.weight.dtype,
            stats_dtype=stats_dtype,
            approx_mode=approx_mode,
            block_size=block_size,
            layer_name=layer_name,
        )
        new.weight = lin.weight
        if lin.bias is not None:
            new.bias = lin.bias
        return new

    def _pc_reset_(self) -> None:
        self._pc_xtx_sum.zero_()
        self._pc_n_sum.zero_()

    def _pc_ensure_stat_buffers(self, device: torch.device) -> None:
        if self._pc_xtx_sum.device != device or self._pc_xtx_sum.dtype != self._pc_stats_dtype:
            self._pc_xtx_sum = self._pc_xtx_sum.to(device=device, dtype=self._pc_stats_dtype)
        if self._pc_n_sum.device != device or self._pc_n_sum.dtype != torch.float32:
            self._pc_n_sum = self._pc_n_sum.to(device=device, dtype=torch.float32)

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        if not _PC_CAPTURE_ENABLED:
            self._pc_reset_()
        elif self.training and torch.is_grad_enabled():
            x = input
            if x.ndim >= 2:
                flat = x.detach().reshape(-1, x.shape[-1])
                if flat.ndim == 2:
                    with torch.no_grad():
                        self._pc_ensure_stat_buffers(flat.device)
                        Xw = flat.to(dtype=self._pc_stats_dtype)
                        if self._pc_kind == 1:
                            self._pc_xtx_sum.add_(Xw.square().sum(dim=0))
                        elif self._pc_kind == 3:
                            D = int(Xw.shape[1])
                            Dp = int(self._pc_Dp)
                            B = int(self._pc_block_size)
                            nb = int(self._pc_nb)
                            if Dp != D:
                                Xw = F.pad(Xw, (0, Dp - D))
                            Xblk = Xw.view(-1, nb, B).transpose(0, 1)
                            self._pc_xtx_sum.baddbmm_(
                                Xblk.transpose(1, 2),
                                Xblk,
                                beta=1.0,
                                alpha=1.0,
                            )
                        else:
                            self._pc_xtx_sum.addmm_(
                                Xw.transpose(0, 1),
                                Xw,
                                beta=1.0,
                                alpha=1.0,
                            )
                        self._pc_n_sum.add_(float(Xw.shape[0]))

        return F.linear(input, self.weight, self.bias)


class _PrecondGPT2Conv1D(nn.Module):
    """Wrapper for transformers Conv1D, which is mathematically a transposed linear."""

    def __init__(
        self,
        nf: int,
        nx: int,
        *,
        device=None,
        dtype=None,
        stats_dtype: torch.dtype = torch.float32,
        approx_mode: str = "auto",
        block_size: int = 128,
        layer_name: str = "",
    ):
        super().__init__()
        self.nf = int(nf)
        self.nx = int(nx)
        self.weight = nn.Parameter(torch.empty(nx, nf, device=device, dtype=dtype))
        self.bias = nn.Parameter(torch.zeros(nf, device=device, dtype=dtype))
        self._pc_name = str(layer_name)
        self._pc_stats_dtype = stats_dtype
        self._pc_approx_mode = str(approx_mode).lower()
        self._pc_block_size = int(block_size)

        mode = self._pc_approx_mode
        if mode == "auto":
            mode = "blockdiag" if self.weight.is_cuda else "full"

        D = int(self.nx)
        B = int(self._pc_block_size)
        if mode == "diag":
            self._pc_kind = 1
            xtx_shape = (D,)
            self._pc_Dp = D
            self._pc_nb = 0
        elif (mode == "blockdiag") and (B > 0) and (D > B):
            self._pc_kind = 3
            Dp = ((D + B - 1) // B) * B
            nb = Dp // B
            xtx_shape = (nb, B, B)
            self._pc_Dp = int(Dp)
            self._pc_nb = int(nb)
        else:
            self._pc_kind = 2
            xtx_shape = (D, D)
            self._pc_Dp = D
            self._pc_nb = 0

        self.register_buffer(
            "_pc_xtx_sum",
            torch.zeros(xtx_shape, device=self.weight.device, dtype=self._pc_stats_dtype),
            persistent=False,
        )
        self.register_buffer(
            "_pc_n_sum",
            torch.zeros((1,), device=self.weight.device, dtype=torch.float32),
            persistent=False,
        )

    @classmethod
    def from_gpt2_conv1d(
        cls,
        conv,
        *,
        stats_dtype: torch.dtype,
        approx_mode: str,
        block_size: int,
        layer_name: str,
    ) -> "_PrecondGPT2Conv1D":
        new = cls(
            nf=conv.nf,
            nx=conv.nx,
            device=conv.weight.device,
            dtype=conv.weight.dtype,
            stats_dtype=stats_dtype,
            approx_mode=approx_mode,
            block_size=block_size,
            layer_name=layer_name,
        )
        new.weight = conv.weight
        new.bias = conv.bias
        return new

    def _pc_reset_(self) -> None:
        self._pc_xtx_sum.zero_()
        self._pc_n_sum.zero_()

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        if not _PC_CAPTURE_ENABLED:
            self._pc_reset_()
        elif self.training and torch.is_grad_enabled():
            x = input
            if x.ndim >= 2:
                flat = x.detach().reshape(-1, x.shape[-1])
                if flat.ndim == 2:
                    with torch.no_grad():
                        Xw = flat.to(dtype=self._pc_stats_dtype)
                        if self._pc_kind == 1:
                            self._pc_xtx_sum.add_(Xw.square().sum(dim=0))
                        elif self._pc_kind == 3:
                            D = int(Xw.shape[1])
                            Dp = int(self._pc_Dp)
                            B = int(self._pc_block_size)
                            nb = int(self._pc_nb)
                            if Dp != D:
                                Xw = F.pad(Xw, (0, Dp - D))
                            Xblk = Xw.view(-1, nb, B).transpose(0, 1)
                            self._pc_xtx_sum.baddbmm_(
                                Xblk.transpose(1, 2),
                                Xblk,
                                beta=1.0,
                                alpha=1.0,
                            )
                        else:
                            self._pc_xtx_sum.addmm_(
                                Xw.transpose(0, 1),
                                Xw,
                                beta=1.0,
                                alpha=1.0,
                            )
                        self._pc_n_sum.add_(float(Xw.shape[0]))

        size_out = input.size()[:-1] + (self.nf,)
        output = torch.addmm(self.bias, input.reshape(-1, input.size(-1)), self.weight)
        return output.view(size_out)


# ---------------------- PrecondConv2d (NEW - stores reduce-SUA stats) ----------------------
class _PrecondConv2d(nn.Conv2d):
    """
    nn.Conv2d that accumulates channel-only covariance stats (REDUCE-SUA).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        bias=True,
        padding_mode='zeros',
        *,
        device=None,
        dtype=None,
        stats_dtype: torch.dtype = torch.float32,
        layer_name: str = "",
    ):
        super().__init__(
            in_channels=int(in_channels),
            out_channels=int(out_channels),
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=int(groups),
            bias=bool(bias),
            padding_mode=padding_mode,
            device=device,
            dtype=dtype,
        )
        self._pc_name = str(layer_name)
        self._pc_stats_dtype = stats_dtype

        # For groups > 1, we store one [Cin_g, Cin_g] block per group
        Cin_g = in_channels // groups
        if groups == 1:
            xtx_shape = (Cin_g, Cin_g)
        else:
            # Store as list-like: [groups, Cin_g, Cin_g]
            xtx_shape = (groups, Cin_g, Cin_g)

        self.register_buffer(
            "_pc_cin_xtx_sum",
            torch.zeros(xtx_shape, device=self.weight.device, dtype=self._pc_stats_dtype),
            persistent=False,
        )
        self.register_buffer(
            "_pc_cin_n_sum",
            torch.zeros((1,), device=self.weight.device, dtype=torch.float32),
            persistent=False,
        )

    @classmethod
    def from_conv2d(
        cls,
        conv: nn.Conv2d,
        *,
        stats_dtype: torch.dtype,
        layer_name: str,
    ) -> "_PrecondConv2d":
        new = cls(
            in_channels=conv.in_channels,
            out_channels=conv.out_channels,
            kernel_size=conv.kernel_size,
            stride=conv.stride,
            padding=conv.padding,
            dilation=conv.dilation,
            groups=conv.groups,
            bias=(conv.bias is not None),
            padding_mode=conv.padding_mode,
            device=conv.weight.device,
            dtype=conv.weight.dtype,
            stats_dtype=stats_dtype,
            layer_name=layer_name,
        )
        new.weight = conv.weight
        if conv.bias is not None:
            new.bias = conv.bias
        return new

    def _pc_reset_(self) -> None:
        self._pc_cin_xtx_sum.zero_()
        self._pc_cin_n_sum.zero_()

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        if not _PC_CAPTURE_ENABLED:
            self._pc_reset_()
        elif self.training and torch.is_grad_enabled():
            with torch.no_grad():
                blocks, N = _conv2d_cin_xtx_blocks_reduce_sua(
                    input.detach(), self, stat_dtype=self._pc_stats_dtype
                )
                # Accumulate
                if self.groups == 1:
                    self._pc_cin_xtx_sum.add_(blocks[0])
                else:
                    for gg, blk in enumerate(blocks):
                        self._pc_cin_xtx_sum[gg].add_(blk)
                self._pc_cin_n_sum.add_(N.item())

        return F.conv2d(
            input,
            self.weight,
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )


# ---------------------- PrecondConv1d (unfold to Linear-like stats) ----------------------
class _PrecondConv1d(nn.Conv1d):
    """
    nn.Conv1d that accumulates right-preconditioner stats by unfolding input
    to [N*L_out, C_in*K], treating it like a Linear layer.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        bias=True,
        padding_mode='zeros',
        *,
        device=None,
        dtype=None,
        stats_dtype: torch.dtype = torch.float32,
        approx_mode: str = "full",
        block_size: int = 128,
        layer_name: str = "",
    ):
        super().__init__(
            in_channels=int(in_channels),
            out_channels=int(out_channels),
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=int(groups),
            bias=bool(bias),
            padding_mode=padding_mode,
            device=device,
            dtype=dtype,
        )
        self._pc_name = str(layer_name)
        self._pc_stats_dtype = stats_dtype
        self._pc_approx_mode = str(approx_mode).lower()
        self._pc_block_size = int(block_size)

        K = self.kernel_size[0] if isinstance(self.kernel_size, tuple) else self.kernel_size
        Cin_g = in_channels // groups
        D = Cin_g * K  # Effective input dim after unfolding

        mode = self._pc_approx_mode
        if mode == "auto":
            mode = "blockdiag" if (device is not None and str(device).startswith("cuda")) else "full"

        B = int(self._pc_block_size)
        if mode == "diag":
            self._pc_kind = 1
            xtx_shape = (groups, D) if groups > 1 else (D,)
            self._pc_Dp = D
            self._pc_nb = 0
        elif (mode == "blockdiag") and (B > 0) and (D > B):
            self._pc_kind = 3
            Dp = ((D + B - 1) // B) * B
            nb = Dp // B
            xtx_shape = (groups, nb, B, B) if groups > 1 else (nb, B, B)
            self._pc_Dp = int(Dp)
            self._pc_nb = int(nb)
        else:
            self._pc_kind = 2
            xtx_shape = (groups, D, D) if groups > 1 else (D, D)
            self._pc_Dp = D
            self._pc_nb = 0

        self._pc_D = D
        self._pc_groups = groups

        self.register_buffer(
            "_pc_xtx_sum",
            torch.zeros(xtx_shape, device=self.weight.device, dtype=self._pc_stats_dtype),
            persistent=False,
        )
        self.register_buffer(
            "_pc_n_sum",
            torch.zeros((1,), device=self.weight.device, dtype=torch.float32),
            persistent=False,
        )

    @classmethod
    def from_conv1d(
        cls,
        conv: nn.Conv1d,
        *,
        stats_dtype: torch.dtype,
        approx_mode: str,
        block_size: int,
        layer_name: str,
    ) -> "_PrecondConv1d":
        new = cls(
            in_channels=conv.in_channels,
            out_channels=conv.out_channels,
            kernel_size=conv.kernel_size,
            stride=conv.stride,
            padding=conv.padding,
            dilation=conv.dilation,
            groups=conv.groups,
            bias=(conv.bias is not None),
            padding_mode=conv.padding_mode,
            device=conv.weight.device,
            dtype=conv.weight.dtype,
            stats_dtype=stats_dtype,
            approx_mode=approx_mode,
            block_size=block_size,
            layer_name=layer_name,
        )
        new.weight = conv.weight
        if conv.bias is not None:
            new.bias = conv.bias
        return new

    def _pc_reset_(self) -> None:
        self._pc_xtx_sum.zero_()
        self._pc_n_sum.zero_()

    def _unfold_input(self, x: torch.Tensor) -> torch.Tensor:
        """Unfold Conv1d input [N, C_in, L] -> [N*L_out, C_in_g*K] per group."""
        K = self.kernel_size[0] if isinstance(self.kernel_size, tuple) else self.kernel_size
        stride = self.stride[0] if isinstance(self.stride, tuple) else self.stride
        pad = self.padding[0] if isinstance(self.padding, tuple) else self.padding

        if pad > 0:
            x = F.pad(x, (pad, pad))

        # [N, C_in, L] -> [N, C_in, L_out, K]
        unfolded = x.unfold(dimension=2, size=K, step=stride)
        return unfolded

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        if not _PC_CAPTURE_ENABLED:
            self._pc_reset_()
        elif self.training and torch.is_grad_enabled():
            with torch.no_grad():
                unfolded = self._unfold_input(input.detach())
                # unfolded: [N, C_in, L_out, K]
                N, Cin, L_out, K = unfolded.shape
                g = self.groups
                Cin_g = Cin // g
                D = Cin_g * K

                Xw = unfolded.to(dtype=self._pc_stats_dtype)

                for gg in range(g):
                    # Slice this group's channels: [N, Cin_g, L_out, K]
                    Xg = Xw[:, gg * Cin_g : (gg + 1) * Cin_g, :, :]
                    # Reshape to [N*L_out, Cin_g*K]
                    flat = Xg.permute(0, 2, 1, 3).reshape(N * L_out, D)

                    if g > 1:
                        xtx_buf = self._pc_xtx_sum[gg]
                    else:
                        xtx_buf = self._pc_xtx_sum

                    if self._pc_kind == 1:
                        xtx_buf.add_(flat.square().sum(dim=0))
                    elif self._pc_kind == 3:
                        Dp = self._pc_Dp
                        B = self._pc_block_size
                        nb = self._pc_nb
                        if Dp != D:
                            flat = F.pad(flat, (0, Dp - D))
                        Xblk = flat.view(-1, nb, B).transpose(0, 1)
                        xtx_buf.baddbmm_(Xblk.transpose(1, 2), Xblk)
                    else:
                        xtx_buf.addmm_(flat.transpose(0, 1), flat)

                self._pc_n_sum.add_(float(N * L_out))

        return F.conv1d(
            input,
            self.weight,
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )


# ---------------------- PrecondConvTranspose1d (unfold to Linear-like stats) ----------------------
class _PrecondConvTranspose1d(nn.ConvTranspose1d):
    """
    nn.ConvTranspose1d that accumulates right-preconditioner stats.
    Uses the same unfolding approach as Conv1d.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size,
        stride=1,
        padding=0,
        output_padding=0,
        groups=1,
        bias=True,
        dilation=1,
        padding_mode='zeros',
        *,
        device=None,
        dtype=None,
        stats_dtype: torch.dtype = torch.float32,
        approx_mode: str = "full",
        block_size: int = 128,
        layer_name: str = "",
    ):
        super().__init__(
            in_channels=int(in_channels),
            out_channels=int(out_channels),
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            groups=int(groups),
            bias=bool(bias),
            dilation=dilation,
            padding_mode=padding_mode,
            device=device,
            dtype=dtype,
        )
        self._pc_name = str(layer_name)
        self._pc_stats_dtype = stats_dtype
        self._pc_approx_mode = str(approx_mode).lower()
        self._pc_block_size = int(block_size)

        K = self.kernel_size[0] if isinstance(self.kernel_size, tuple) else self.kernel_size
        # For ConvTranspose1d, weight is [C_in, C_out/groups, K]
        # The input has C_in channels, so we unfold over C_in_g = C_in / groups
        Cin_g = in_channels // groups
        D = Cin_g * K

        mode = self._pc_approx_mode
        if mode == "auto":
            mode = "blockdiag" if (device is not None and str(device).startswith("cuda")) else "full"

        B = int(self._pc_block_size)
        if mode == "diag":
            self._pc_kind = 1
            xtx_shape = (groups, D) if groups > 1 else (D,)
            self._pc_Dp = D
            self._pc_nb = 0
        elif (mode == "blockdiag") and (B > 0) and (D > B):
            self._pc_kind = 3
            Dp = ((D + B - 1) // B) * B
            nb = Dp // B
            xtx_shape = (groups, nb, B, B) if groups > 1 else (nb, B, B)
            self._pc_Dp = int(Dp)
            self._pc_nb = int(nb)
        else:
            self._pc_kind = 2
            xtx_shape = (groups, D, D) if groups > 1 else (D, D)
            self._pc_Dp = D
            self._pc_nb = 0

        self._pc_D = D
        self._pc_groups = groups

        self.register_buffer(
            "_pc_xtx_sum",
            torch.zeros(xtx_shape, device=self.weight.device, dtype=self._pc_stats_dtype),
            persistent=False,
        )
        self.register_buffer(
            "_pc_n_sum",
            torch.zeros((1,), device=self.weight.device, dtype=torch.float32),
            persistent=False,
        )

    @classmethod
    def from_conv_transpose1d(
        cls,
        conv: nn.ConvTranspose1d,
        *,
        stats_dtype: torch.dtype,
        approx_mode: str,
        block_size: int,
        layer_name: str,
    ) -> "_PrecondConvTranspose1d":
        new = cls(
            in_channels=conv.in_channels,
            out_channels=conv.out_channels,
            kernel_size=conv.kernel_size,
            stride=conv.stride,
            padding=conv.padding,
            output_padding=conv.output_padding,
            groups=conv.groups,
            bias=(conv.bias is not None),
            dilation=conv.dilation,
            padding_mode=conv.padding_mode,
            device=conv.weight.device,
            dtype=conv.weight.dtype,
            stats_dtype=stats_dtype,
            approx_mode=approx_mode,
            block_size=block_size,
            layer_name=layer_name,
        )
        new.weight = conv.weight
        if conv.bias is not None:
            new.bias = conv.bias
        return new

    def _pc_reset_(self) -> None:
        self._pc_xtx_sum.zero_()
        self._pc_n_sum.zero_()

    def _unfold_input(self, x: torch.Tensor) -> torch.Tensor:
        """Unfold ConvTranspose1d input [N, C_in, L] -> unfolded patches."""
        K = self.kernel_size[0] if isinstance(self.kernel_size, tuple) else self.kernel_size
        stride = self.stride[0] if isinstance(self.stride, tuple) else self.stride
        pad = self.padding[0] if isinstance(self.padding, tuple) else self.padding

        if pad > 0:
            x = F.pad(x, (pad, pad))

        unfolded = x.unfold(dimension=2, size=K, step=stride)
        return unfolded

    def forward(self, input: torch.Tensor, output_size=None) -> torch.Tensor:  # type: ignore[override]
        if not _PC_CAPTURE_ENABLED:
            self._pc_reset_()
        elif self.training and torch.is_grad_enabled():
            with torch.no_grad():
                unfolded = self._unfold_input(input.detach())
                N, Cin, L_out, K = unfolded.shape
                g = self.groups
                Cin_g = Cin // g
                D = Cin_g * K

                Xw = unfolded.to(dtype=self._pc_stats_dtype)

                for gg in range(g):
                    Xg = Xw[:, gg * Cin_g : (gg + 1) * Cin_g, :, :]
                    flat = Xg.permute(0, 2, 1, 3).reshape(N * L_out, D)

                    if g > 1:
                        xtx_buf = self._pc_xtx_sum[gg]
                    else:
                        xtx_buf = self._pc_xtx_sum

                    if self._pc_kind == 1:
                        xtx_buf.add_(flat.square().sum(dim=0))
                    elif self._pc_kind == 3:
                        Dp = self._pc_Dp
                        B = self._pc_block_size
                        nb = self._pc_nb
                        if Dp != D:
                            flat = F.pad(flat, (0, Dp - D))
                        Xblk = flat.view(-1, nb, B).transpose(0, 1)
                        xtx_buf.baddbmm_(Xblk.transpose(1, 2), Xblk)
                    else:
                        xtx_buf.addmm_(flat.transpose(0, 1), flat)

                self._pc_n_sum.add_(float(N * L_out))

        return F.conv_transpose1d(
            input,
            self.weight,
            self.bias,
            self.stride,
            self.padding,
            self.output_padding,
            self.groups,
            self.dilation,
        )


# ---------------------- Hooks ----------------------
class _RightHooks(nn.Module):
    """
    Wraps Linear, Conv1d, ConvTranspose1d, and Conv2d layers to accumulate stats.
    """

    def __init__(
        self,
        *,
        include_names: Optional[Iterable[str]] = None,
        exclude_names: Optional[Iterable[str]] = None,
        exclude_modules: Iterable[nn.Module] = (),
        stats_dtype: torch.dtype = torch.float32,
        approx_mode: str = "auto",
        block_size: int = 128,
    ):
        super().__init__()
        self.layers = []
        self.layer_infos = []
        self._handles = []
        self.include_names = tuple(include_names or ())
        self.exclude_names = set(exclude_names or [])
        self.exclude_modules = set(exclude_modules)
        self.stats_dtype = stats_dtype
        self.approx_mode = str(approx_mode).lower()
        self.block_size = int(block_size)

    def _skip(self, name: str, mod: nn.Module) -> bool:
        if mod in self.exclude_modules:
            return True
        if self.include_names and not any(tag in name for tag in self.include_names):
            return True
        if any(tag in name for tag in self.exclude_names):
            return True
        return False

    def attach(self, model: nn.Module):
        # Collect layers to wrap
        to_wrap_linear = []
        to_wrap_gpt2_conv1d = []
        to_wrap_conv1d = []
        to_wrap_conv_transpose1d = []
        to_wrap_conv2d = []
        for name, m in model.named_modules():
            if not name:
                continue
            if isinstance(m, (_PrecondLinear, _PrecondGPT2Conv1D, _PrecondConv2d, _PrecondConv1d, _PrecondConvTranspose1d)):
                continue
            if self._skip(name, m):
                continue
            W = getattr(m, "weight", None)
            if W is None or (not W.requires_grad):
                continue
            if isinstance(m, nn.Linear):
                to_wrap_linear.append((name, m))
            elif HFConv1D is not None and isinstance(m, HFConv1D):
                to_wrap_gpt2_conv1d.append((name, m))
            elif isinstance(m, nn.ConvTranspose1d):
                to_wrap_conv_transpose1d.append((name, m))
            elif isinstance(m, nn.Conv1d):
                to_wrap_conv1d.append((name, m))
            elif isinstance(m, nn.Conv2d):
                to_wrap_conv2d.append((name, m))

        # Wrap Linear layers
        for name, lin in to_wrap_linear:
            parent, attr = _get_parent_module(model, name)
            wrapped = _PrecondLinear.from_linear(
                lin,
                stats_dtype=self.stats_dtype,
                approx_mode=self.approx_mode,
                block_size=self.block_size,
                layer_name=name,
            )
            setattr(parent, attr, wrapped)
            self.layers.append(wrapped)
            self.layer_infos.append((name, "Linear", tuple(lin.weight.shape)))

        # Wrap GPT-2 Conv1D layers
        for name, conv in to_wrap_gpt2_conv1d:
            parent, attr = _get_parent_module(model, name)
            wrapped = _PrecondGPT2Conv1D.from_gpt2_conv1d(
                conv,
                stats_dtype=self.stats_dtype,
                approx_mode=self.approx_mode,
                block_size=self.block_size,
                layer_name=name,
            )
            setattr(parent, attr, wrapped)
            self.layers.append(wrapped)
            self.layer_infos.append((name, "GPT2Conv1D", tuple(conv.weight.shape)))

        # Wrap Conv1d layers
        for name, conv in to_wrap_conv1d:
            parent, attr = _get_parent_module(model, name)
            wrapped = _PrecondConv1d.from_conv1d(
                conv,
                stats_dtype=self.stats_dtype,
                approx_mode=self.approx_mode,
                block_size=self.block_size,
                layer_name=name,
            )
            setattr(parent, attr, wrapped)
            self.layers.append(wrapped)
            self.layer_infos.append((name, "Conv1d", tuple(conv.weight.shape)))

        # Wrap ConvTranspose1d layers
        for name, conv in to_wrap_conv_transpose1d:
            parent, attr = _get_parent_module(model, name)
            wrapped = _PrecondConvTranspose1d.from_conv_transpose1d(
                conv,
                stats_dtype=self.stats_dtype,
                approx_mode=self.approx_mode,
                block_size=self.block_size,
                layer_name=name,
            )
            setattr(parent, attr, wrapped)
            self.layers.append(wrapped)
            self.layer_infos.append((name, "ConvTranspose1d", tuple(conv.weight.shape)))

        # Wrap Conv2d layers
        for name, conv in to_wrap_conv2d:
            parent, attr = _get_parent_module(model, name)
            wrapped = _PrecondConv2d.from_conv2d(
                conv,
                stats_dtype=self.stats_dtype,
                layer_name=name,
            )
            setattr(parent, attr, wrapped)
            self.layers.append(wrapped)
            self.layer_infos.append((name, "Conv2d", tuple(conv.weight.shape)))

        return self

    def close(self):
        self._handles.clear()


# ---------------------- Optimizer Wrapper ----------------------
class RightPrecondWrapper(Optimizer):
    """
    Wraps a base optimizer; right-preconditions weight grads for Linear, Conv1d,
    ConvTranspose1d, and Conv2d. Conv1d/ConvTranspose1d use unfolding to Linear-like
    format. Conv2d uses REDUCE-SUA (channel-only covariance).
    """

    def __init__(
        self,
        model: nn.Module,
        base_optimizer: Optimizer,
        *,
        damping: float = 1e-4,
        damping_mode: str = "trace",
        jitter_scale: float = 1e-4,
        max_backoff: int = 3,
        device: Optional[torch.device] = None,
        include_names: Optional[Iterable[str]] = None,
        exclude_names: Optional[Iterable[str]] = None,
        use_ema: bool = False,
        ema_betas: Tuple[float, float] = (0.0, 0.95),
        ema_bias_correction: bool = True,
        ema_dtype: torch.dtype = torch.float32,
        ema_eps: float = 1e-12,
        clip_grad_norm: Optional[float] = None,
        clip_norm_type: float = 2.0,
        sync_stats_ddp: bool = True,
        finite_check_every: int = 0,
        trace_floor_damping: float = 1e-4,
        trace_floor_jitter: float = 1e-6,
        approx_mode: str = "full",
        block_size: int = 128,
    ):
        self.base_optimizer = base_optimizer
        old_state = base_optimizer.state
        super().__init__(base_optimizer.param_groups, base_optimizer.defaults)
        base_optimizer.state = old_state

        assert damping_mode in ("trace", "constant")
        self.model = model
        self.damping = float(damping)
        self.damping_mode = damping_mode
        self.jitter_scale = float(jitter_scale)
        self.max_backoff = int(max_backoff)
        self.device_override = device

        self.approx_mode = str(approx_mode).lower()
        self.block_size = int(block_size)

        self._hooks = _RightHooks(
            include_names=include_names,
            exclude_names=exclude_names,
            stats_dtype=torch.float32,
            approx_mode=self.approx_mode,
            block_size=self.block_size,
        ).attach(model)
        self.hooked_layers = tuple(self._hooks.layer_infos)

        self.use_ema = bool(use_ema)
        b1, b2 = ema_betas
        assert 0.0 <= b1 < 1.0 and 0.0 <= b2 < 1.0
        self.ema_beta1 = float(b1)
        self.ema_beta2 = float(b2)
        self.ema_bias_correction = bool(ema_bias_correction)
        self.ema_dtype = ema_dtype
        self.ema_eps = float(ema_eps)
        self._pc_state = {}

        self.clip_grad_norm = clip_grad_norm
        self.clip_norm_type = clip_norm_type
        self._clip_params_cache = [p for g in self.param_groups for p in g["params"]]

        self.sync_stats_ddp = bool(sync_stats_ddp)
        self.finite_check_every = int(finite_check_every)
        self._step_count = 0

        self.trace_floor_damping = float(trace_floor_damping)
        self.trace_floor_jitter = float(trace_floor_jitter)

        logger.info(
            "[RightPrecondWrapper] approx_mode=%s block_size=%s hooked_layers=%s",
            self.approx_mode,
            self.block_size,
            len(self.hooked_layers),
        )

    @property
    def state(self):
        return self.base_optimizer.state

    @state.setter
    def state(self, s):
        self.base_optimizer.state = s

    @property
    def param_groups(self):
        return self.base_optimizer.param_groups

    @param_groups.setter
    def param_groups(self, pg):
        self.base_optimizer.param_groups = pg

    @property
    def defaults(self):
        return self.base_optimizer.defaults

    @defaults.setter
    def defaults(self, d):
        self.base_optimizer.defaults = d

    def add_param_group(self, param_group):
        self.base_optimizer.add_param_group(param_group)
        self._clip_params_cache = [p for g in self.param_groups for p in g["params"]]

    def _get_ema_step(self, W: torch.Tensor) -> int:
        st = self._pc_state.setdefault(W, {})
        step = int(st.get("pc_ema_step", 0)) + 1
        st["pc_ema_step"] = step
        return step

    def _bias_correct(self, t: torch.Tensor, beta: float, step: int) -> torch.Tensor:
        if not self.ema_bias_correction:
            return t
        denom = 1.0 - (beta ** step)
        denom = max(denom, self.ema_eps)
        return t / denom

    def _maybe_allreduce_stats_(self, t: torch.Tensor):
        if self.sync_stats_ddp and _ddp_on():
            _allreduce_sum_(t)
        return t

    def _clip_grads(self):
        if self.clip_grad_norm is None:
            return
        torch.nn.utils.clip_grad_norm_(
            self._clip_params_cache,
            max_norm=self.clip_grad_norm,
            norm_type=self.clip_norm_type,
        )

    @torch.no_grad()
    def step(self, closure=None):
        """
        Precondition gradients for Linear, Conv1d, ConvTranspose1d (with blockdiag support) and Conv2d (reduce-SUA).
        """
        self._step_count += 1

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        try:
            block_groups = {}

            for m in self._hooks.layers:
                W = getattr(m, "weight", None)
                if W is None:
                    continue
                gW = W.grad
                if gW is None:
                    continue

                if W.ndim < 2:
                    continue

                dev = self.device_override or gW.device

                # ============================================================
                # Conv2d path (REDUCE-SUA)
                # ============================================================
                if isinstance(m, _PrecondConv2d):
                    cin_xtx_sum = getattr(m, "_pc_cin_xtx_sum", None)
                    cin_n_sum = getattr(m, "_pc_cin_n_sum", None)
                    if cin_xtx_sum is None or cin_n_sum is None:
                        continue

                    g = m.groups
                    Cout = m.out_channels
                    Cout_g = Cout // g
                    Cin_total = m.in_channels
                    Cin_g = Cin_total // g
                    kH, kW = m.kernel_size

                    G_full = gW.to(dev)

                    # EMA grad (per-param)
                    if self.use_ema:
                        step_i = self._get_ema_step(W)
                        st = self._pc_state.setdefault(W, {})

                        exp_avg = st.get("pc_exp_avg", None)
                        if exp_avg is None or exp_avg.shape != gW.shape:
                            exp_avg = st["pc_exp_avg"] = torch.zeros_like(
                                gW, device=gW.device, dtype=self.ema_dtype
                            )
                        exp_avg.mul_(self.ema_beta1).add_(
                            gW.to(self.ema_dtype), alpha=(1.0 - self.ema_beta1)
                        )

                        denom1 = 1.0
                        if self.ema_bias_correction:
                            denom1 = max(1.0 - (self.ema_beta1 ** step_i), self.ema_eps)

                        G_hat = (exp_avg / denom1).to(dev).to(G_full.dtype)
                    else:
                        st = self._pc_state.setdefault(W, {})
                        G_hat = G_full

                    # Sync stats
                    cin_xtx_dev = cin_xtx_sum.to(dev, dtype=self.ema_dtype)
                    cin_n_dev = cin_n_sum.to(dev, dtype=torch.float32)
                    self._maybe_allreduce_stats_(cin_xtx_dev)
                    self._maybe_allreduce_stats_(cin_n_dev)
                    denom = cin_n_dev[0].clamp_min(1.0)

                    # EMA covariance blocks
                    if self.use_ema:
                        exp_blocks = st.get("pc_exp_Sin_blocks", None)
                        need_init = (
                            exp_blocks is None
                            or len(exp_blocks) != g
                            or exp_blocks[0].shape != (Cin_g, Cin_g)
                        )
                        if need_init:
                            exp_blocks = st["pc_exp_Sin_blocks"] = [
                                torch.zeros((Cin_g, Cin_g), device=dev, dtype=self.ema_dtype)
                                for _ in range(g)
                            ]
                    else:
                        exp_blocks = None

                    out = torch.empty_like(G_hat)

                    for gg in range(g):
                        # Extract this group's block
                        if g == 1:
                            XtXg = cin_xtx_dev
                        else:
                            XtXg = cin_xtx_dev[gg]

                        C_b = _symmetrize(XtXg / denom)

                        if self.use_ema:
                            exp_g = exp_blocks[gg]
                            exp_g.mul_(self.ema_beta2).add_(C_b, alpha=(1.0 - self.ema_beta2))
                            C_hat = self._bias_correct(exp_g, self.ema_beta2, step_i)
                        else:
                            C_hat = C_b

                        if self.finite_check_every and (self._step_count % self.finite_check_every == 0):
                            if not torch.isfinite(C_hat).all():
                                raise RuntimeError(
                                    f"Non-finite Conv2d(Cin) in {getattr(m, '_pc_name', '')} group {gg}"
                                )

                        tr = torch.trace(C_hat).clamp_min(0.0)
                        if self.damping_mode == "trace":
                            lam = (tr * self.damping).clamp_min(self.trace_floor_damping)
                            jitter = (tr * self.jitter_scale).clamp_min(self.trace_floor_jitter)
                        else:
                            lam = tr.new_tensor(self.damping).clamp_min(self.trace_floor_damping)
                            jitter = tr.new_tensor(self.jitter_scale).clamp_min(self.trace_floor_jitter)

                        A = C_hat.clone()
                        A.diagonal().add_(lam)
                        A = A.float()

                        # Slice this group's output channels
                        o0 = gg * Cout_g
                        o1 = (gg + 1) * Cout_g

                        Gg = G_hat[o0:o1, :, :, :]
                        Gmat = Gg.permute(0, 2, 3, 1).reshape(-1, Cin_g)

                        B = Gmat.t().to(torch.float32)
                        Xsol, _, is_fallback = _safe_cholesky_solve(
                            A, B, jitter.to(dtype=A.dtype), self.max_backoff
                        )
                        if is_fallback or (Xsol is None):
                            continue

                        Gpre = Xsol.t().to(G_full.dtype)
                        Gout = Gpre.reshape(Cout_g, kH, kW, Cin_g).permute(0, 3, 1, 2).contiguous()
                        out[o0:o1, :, :, :].copy_(Gout)

                    gW.copy_(out.to(gW.device))
                    continue

                # ============================================================
                # Conv1d / ConvTranspose1d path (unfold stats, reshape grad)
                # ============================================================
                if isinstance(m, (_PrecondConv1d, _PrecondConvTranspose1d)):
                    XtX_sum = getattr(m, "_pc_xtx_sum", None)
                    n_sum = getattr(m, "_pc_n_sum", None)
                    if XtX_sum is None or n_sum is None:
                        continue

                    g = m._pc_groups
                    K = m.kernel_size[0] if isinstance(m.kernel_size, tuple) else m.kernel_size

                    if isinstance(m, _PrecondConvTranspose1d):
                        # ConvTranspose1d weight: [C_in, C_out/g, K]
                        # Input has C_in channels, unfolded to [N*L_out, C_in_g*K], so D = Cin_g*K
                        # Grad group slice: [Cin_g, Cout_g, K] -> permute to [Cout_g, Cin_g*K] for solve
                        Cin = m.in_channels
                        Cout = m.out_channels
                        Cout_g = Cout // g
                        Cin_g = Cin // g
                    else:
                        # Conv1d weight: [C_out, C_in/g, K]
                        Cout = m.out_channels
                        Cin = m.in_channels
                        Cout_g = Cout // g
                        Cin_g = Cin // g

                    D = Cin_g * K

                    G_full = gW.to(dev)

                    # EMA grad
                    if self.use_ema:
                        step_i = self._get_ema_step(W)
                        st = self._pc_state.setdefault(W, {})
                        exp_avg = st.get("pc_exp_avg", None)
                        if exp_avg is None or exp_avg.shape != gW.shape:
                            exp_avg = st["pc_exp_avg"] = torch.zeros_like(
                                gW, device=gW.device, dtype=self.ema_dtype
                            )
                        exp_avg.mul_(self.ema_beta1).add_(
                            gW.to(self.ema_dtype), alpha=(1.0 - self.ema_beta1)
                        )
                        denom1 = 1.0
                        if self.ema_bias_correction:
                            denom1 = max(1.0 - (self.ema_beta1 ** step_i), self.ema_eps)
                        G_hat = (exp_avg / denom1).to(dev).to(G_full.dtype)
                    else:
                        st = self._pc_state.setdefault(W, {})
                        G_hat = G_full
                        step_i = None

                    out = torch.empty_like(G_hat)

                    for gg in range(g):
                        # Get covariance for this group
                        if g > 1:
                            XtXg = XtX_sum[gg].to(dev, dtype=self.ema_dtype)
                        else:
                            XtXg = XtX_sum.to(dev, dtype=self.ema_dtype)

                        n_dev = n_sum.to(dev, dtype=torch.float32)
                        self._maybe_allreduce_stats_(XtXg)
                        self._maybe_allreduce_stats_(n_dev)
                        denom = n_dev[0].clamp_min(1.0)

                        kind = m._pc_kind

                        if kind == 1:
                            # Diagonal
                            C_b = XtXg / denom
                        elif kind == 3:
                            # Block-diagonal
                            C_b = XtXg / denom
                            # Symmetrize each block
                            C_b = 0.5 * (C_b + C_b.transpose(-1, -2))
                        else:
                            # Full
                            C_b = _symmetrize(XtXg / denom)

                        # EMA covariance
                        if self.use_ema:
                            exp_key = f"pc_exp_Sin_g{gg}"
                            exp_Sin = st.get(exp_key, None)
                            if exp_Sin is None or exp_Sin.shape != C_b.shape:
                                exp_Sin = st[exp_key] = torch.zeros_like(C_b, device=dev, dtype=self.ema_dtype)
                            exp_Sin.mul_(self.ema_beta2).add_(C_b, alpha=(1.0 - self.ema_beta2))
                            C_hat = self._bias_correct(exp_Sin, self.ema_beta2, step_i)
                        else:
                            C_hat = C_b

                        # Extract gradient for this group and reshape
                        if isinstance(m, _PrecondConvTranspose1d):
                            # Weight: [C_in, C_out_g, K], group slice over dim 0
                            Gg = G_hat[gg * Cin_g : (gg + 1) * Cin_g, :, :]  # [Cin_g, Cout_g, K]
                            # Permute to [Cout_g, Cin_g, K] then flatten to [Cout_g, Cin_g*K]
                            Gmat = Gg.permute(1, 0, 2).reshape(Cout_g, D)
                        else:
                            # Conv1d weight: [C_out, C_in_g, K], group slice over dim 0
                            Gg = G_hat[gg * Cout_g : (gg + 1) * Cout_g, :, :]  # [Cout_g, Cin_g, K]
                            Gmat = Gg.reshape(Cout_g, D)

                        # Solve G' = G @ (C + λI)^{-1}
                        if kind == 1:
                            # Diagonal solve
                            tr = C_hat.sum().clamp_min(0.0)
                            if self.damping_mode == "trace":
                                lam = (tr * self.damping).clamp_min(self.trace_floor_damping)
                                jit = (tr * self.jitter_scale).clamp_min(self.trace_floor_jitter)
                            else:
                                lam = tr.new_tensor(self.damping).clamp_min(self.trace_floor_damping)
                                jit = tr.new_tensor(self.jitter_scale).clamp_min(self.trace_floor_jitter)
                            A_diag = C_hat.float()
                            A_diag.add_(lam + jit)
                            Gpre = Gmat.float() * A_diag.reciprocal().unsqueeze(0)
                        elif kind == 3:
                            # Block-diagonal solve
                            nb = m._pc_nb
                            bs = m._pc_block_size
                            Dp = m._pc_Dp

                            tr = C_hat.diagonal(dim1=-2, dim2=-1).sum().clamp_min(0.0)
                            if self.damping_mode == "trace":
                                lam = (tr * self.damping).clamp_min(self.trace_floor_damping)
                                jit = (tr * self.jitter_scale).clamp_min(self.trace_floor_jitter)
                            else:
                                lam = tr.new_tensor(self.damping).clamp_min(self.trace_floor_damping)
                                jit = tr.new_tensor(self.jitter_scale).clamp_min(self.trace_floor_jitter)

                            A_blk = C_hat.float()
                            A_blk.diagonal(dim1=-2, dim2=-1).add_(lam)

                            # Reshape gradient: pad to Dp, then block
                            B_mat = Gmat.t().float()  # [D, Cout_g]
                            if Dp != D:
                                B_mat = F.pad(B_mat, (0, 0, 0, Dp - D))
                            B_blk = B_mat.reshape(nb, bs, -1)

                            Xblk, _, is_fallback = _safe_cholesky_solve_batched(
                                A_blk, B_blk, jit.to(dtype=A_blk.dtype), self.max_backoff
                            )
                            if is_fallback or Xblk is None:
                                # Keep original gradient for this group
                                if isinstance(m, _PrecondConvTranspose1d):
                                    out[gg * Cin_g : (gg + 1) * Cin_g, :, :].copy_(Gg)
                                else:
                                    out[gg * Cout_g : (gg + 1) * Cout_g, :, :].copy_(Gg)
                                continue
                            Xfull = Xblk.reshape(Dp, -1)[:D, :]
                            Gpre = Xfull.t()  # [Cout_g, D]
                        else:
                            # Full solve
                            A_full = C_hat.float().clone()
                            tr = torch.trace(A_full).clamp_min(0.0)
                            if self.damping_mode == "trace":
                                lam = (tr * self.damping).clamp_min(self.trace_floor_damping)
                                jit = (tr * self.jitter_scale).clamp_min(self.trace_floor_jitter)
                            else:
                                lam = tr.new_tensor(self.damping).clamp_min(self.trace_floor_damping)
                                jit = tr.new_tensor(self.jitter_scale).clamp_min(self.trace_floor_jitter)

                            A_full.diagonal().add_(lam)
                            B_mat = Gmat.t().float()  # [D, Cout_g]

                            Xsol, _, is_fallback = _safe_cholesky_solve(
                                A_full, B_mat, jit.to(dtype=A_full.dtype), self.max_backoff
                            )
                            if is_fallback or Xsol is None:
                                if isinstance(m, _PrecondConvTranspose1d):
                                    out[gg * Cin_g : (gg + 1) * Cin_g, :, :].copy_(Gg)
                                else:
                                    out[gg * Cout_g : (gg + 1) * Cout_g, :, :].copy_(Gg)
                                continue
                            Gpre = Xsol.t()  # [Cout_g, D]

                        # Reshape preconditioned gradient back to conv weight shape
                        if isinstance(m, _PrecondConvTranspose1d):
                            # Gpre: [Cout_g, D] = [Cout_g, Cin_g*K]
                            # Need to go back to [Cin_g, Cout_g, K]
                            Gout = Gpre.to(G_full.dtype).reshape(Cout_g, Cin_g, K).permute(1, 0, 2).contiguous()
                            out[gg * Cin_g : (gg + 1) * Cin_g, :, :].copy_(Gout)
                        else:
                            # Gpre: [Cout_g, D] = [Cout_g, Cin_g*K]
                            # Need to go back to [Cout_g, Cin_g, K]
                            Gout = Gpre.to(G_full.dtype).reshape(Cout_g, Cin_g, K).contiguous()
                            out[gg * Cout_g : (gg + 1) * Cout_g, :, :].copy_(Gout)

                    gW.copy_(out.to(gW.device))
                    continue

                # ============================================================
                # GPT-2 Conv1D path (weight stored as [in, out])
                # ============================================================
                if isinstance(m, _PrecondGPT2Conv1D):
                    XtX_sum = getattr(m, "_pc_xtx_sum", None)
                    n_sum = getattr(m, "_pc_n_sum", None)
                    if XtX_sum is None or n_sum is None:
                        continue

                    XTX = XtX_sum.to(dev, dtype=self.ema_dtype)
                    n = n_sum.to(dev, dtype=torch.float32)

                    self._maybe_allreduce_stats_(XTX)
                    self._maybe_allreduce_stats_(n)

                    denom = n[0].clamp_min(1.0)
                    Sin_b = XTX
                    Sin_b.div_(denom)
                    kind = int(Sin_b.ndim)
                    if kind not in (1, 2, 3):
                        continue

                    if self.use_ema:
                        step_i = self._get_ema_step(W)
                        st = self._pc_state.setdefault(W, {})

                        exp_avg = st.get("pc_exp_avg", None)
                        if exp_avg is None or exp_avg.shape != gW.shape:
                            exp_avg = st["pc_exp_avg"] = torch.zeros_like(
                                gW, device=gW.device, dtype=self.ema_dtype
                            )
                        exp_avg.mul_(self.ema_beta1).add_(
                            gW.to(self.ema_dtype), alpha=(1.0 - self.ema_beta1)
                        )

                        denom1 = 1.0
                        if self.ema_bias_correction:
                            denom1 = max(1.0 - (self.ema_beta1 ** step_i), self.ema_eps)

                        if kind == 1:
                            exp_Sin = st.get("pc_exp_Sin", None)
                            if exp_Sin is None or exp_Sin.shape != Sin_b.shape:
                                exp_Sin = st["pc_exp_Sin"] = torch.zeros_like(
                                    Sin_b, device=dev, dtype=self.ema_dtype
                                )
                            exp_Sin.mul_(self.ema_beta2).add_(
                                Sin_b, alpha=(1.0 - self.ema_beta2)
                            )

                            A = exp_Sin.to(device=dev, dtype=torch.float32)
                            if self.ema_bias_correction:
                                denom2 = max(1.0 - (self.ema_beta2 ** step_i), self.ema_eps)
                                A.div_(denom2)

                            tr = A.sum().clamp_min(0.0)
                            if self.damping_mode == "trace":
                                lam = (tr * self.damping).clamp_min(self.trace_floor_damping)
                                jitter = (tr * self.jitter_scale).clamp_min(self.trace_floor_jitter)
                            else:
                                lam = tr.new_tensor(self.damping).clamp_min(self.trace_floor_damping)
                                jitter = tr.new_tensor(self.jitter_scale).clamp_min(self.trace_floor_jitter)

                            A.add_(lam + jitter)
                            gW.copy_(exp_avg.div(denom1).to(device=gW.device, dtype=gW.dtype))
                            gW.mul_(A.reciprocal().unsqueeze(1).to(device=gW.device, dtype=gW.dtype))
                            continue

                        B = exp_avg.to(device=dev, dtype=torch.float32)
                        if self.ema_bias_correction:
                            B.div_(denom1)

                        exp_Sin = st.get("pc_exp_Sin", None)
                        if exp_Sin is None or exp_Sin.shape != Sin_b.shape:
                            exp_Sin = st["pc_exp_Sin"] = torch.zeros_like(
                                Sin_b, device=dev, dtype=self.ema_dtype
                            )
                        exp_Sin.mul_(self.ema_beta2).add_(
                            Sin_b, alpha=(1.0 - self.ema_beta2)
                        )

                        if exp_Sin.dtype == torch.float32 and exp_Sin.device == dev:
                            A = exp_Sin.clone()
                        else:
                            A = exp_Sin.to(device=dev, dtype=torch.float32)
                        if self.ema_bias_correction:
                            denom2 = max(1.0 - (self.ema_beta2 ** step_i), self.ema_eps)
                            A.div_(denom2)
                    else:
                        if kind == 1:
                            A = Sin_b.to(device=dev, dtype=torch.float32)
                            tr = A.sum().clamp_min(0.0)
                            if self.damping_mode == "trace":
                                lam = (tr * self.damping).clamp_min(self.trace_floor_damping)
                                jitter = (tr * self.jitter_scale).clamp_min(self.trace_floor_jitter)
                            else:
                                lam = tr.new_tensor(self.damping).clamp_min(self.trace_floor_damping)
                                jitter = tr.new_tensor(self.jitter_scale).clamp_min(self.trace_floor_jitter)
                            A.add_(lam + jitter)
                            gW.mul_(A.reciprocal().unsqueeze(1).to(device=gW.device, dtype=gW.dtype))
                            continue

                        B = gW.to(device=dev, dtype=torch.float32)
                        if Sin_b.dtype == torch.float32:
                            A = Sin_b
                        else:
                            A = Sin_b.to(device=dev, dtype=torch.float32)

                    if self.finite_check_every and (self._step_count % self.finite_check_every == 0):
                        if not torch.isfinite(A).all():
                            raise RuntimeError(
                                f"Non-finite Sin in {getattr(m, '_pc_name', '')}"
                            )

                    if kind == 3:
                        nb, bs, _ = A.shape
                        D_in = int(gW.shape[0])
                        Dp = int(nb * bs)

                        tr = A.diagonal(dim1=-2, dim2=-1).sum().clamp_min(0.0)
                        if self.damping_mode == "trace":
                            lam = (tr * self.damping).clamp_min(self.trace_floor_damping)
                            jitter = (tr * self.jitter_scale).clamp_min(self.trace_floor_jitter)
                        else:
                            lam = tr.new_tensor(self.damping).clamp_min(self.trace_floor_damping)
                            jitter = tr.new_tensor(self.jitter_scale).clamp_min(self.trace_floor_jitter)

                        A.diagonal(dim1=-2, dim2=-1).add_(lam)
                        key = ("gpt2conv1d", dev, int(nb), int(bs), int(B.shape[1]))
                        block_groups.setdefault(key, []).append((gW, A, B, D_in, Dp, jitter.to(dtype=A.dtype)))
                        continue

                    tr = torch.trace(A).clamp_min(0.0)
                    if self.damping_mode == "trace":
                        lam = (tr * self.damping).clamp_min(self.trace_floor_damping)
                        jitter = (tr * self.jitter_scale).clamp_min(self.trace_floor_jitter)
                    else:
                        lam = tr.new_tensor(self.damping).clamp_min(self.trace_floor_damping)
                        jitter = tr.new_tensor(self.jitter_scale).clamp_min(self.trace_floor_jitter)

                    A.diagonal().add_(lam)
                    Xsol, _, is_fallback = _safe_cholesky_solve(
                        A, B, jitter.to(dtype=A.dtype), self.max_backoff
                    )
                    if is_fallback or (Xsol is None):
                        continue

                    Gp = Xsol.to(dtype=gW.dtype)
                    if Gp.device != gW.device:
                        Gp = Gp.to(gW.device)
                    gW.copy_(Gp)
                    continue

                # ============================================================
                # Linear path (original blockdiag logic)
                # ============================================================
                if isinstance(m, _PrecondLinear):
                    XtX_sum = getattr(m, "_pc_xtx_sum", None)
                    n_sum = getattr(m, "_pc_n_sum", None)
                    if XtX_sum is None or n_sum is None:
                        continue

                    XTX = XtX_sum.to(dev, dtype=self.ema_dtype)
                    n = n_sum.to(dev, dtype=torch.float32)

                    self._maybe_allreduce_stats_(XTX)
                    self._maybe_allreduce_stats_(n)

                    denom = n[0].clamp_min(1.0)

                    Sin_b = XTX
                    Sin_b.div_(denom)

                    kind = int(Sin_b.ndim)
                    if kind not in (1, 2, 3):
                        continue

                    if self.use_ema:
                        step_i = self._get_ema_step(W)
                        st = self._pc_state.setdefault(W, {})

                        exp_avg = st.get("pc_exp_avg", None)
                        if exp_avg is None or exp_avg.shape != gW.shape:
                            exp_avg = st["pc_exp_avg"] = torch.zeros_like(
                                gW, device=gW.device, dtype=self.ema_dtype
                            )
                        exp_avg.mul_(self.ema_beta1).add_(
                            gW.to(self.ema_dtype), alpha=(1.0 - self.ema_beta1)
                        )

                        denom1 = 1.0
                        if self.ema_bias_correction:
                            denom1 = max(1.0 - (self.ema_beta1 ** step_i), self.ema_eps)

                        if kind == 1:
                            exp_Sin = st.get("pc_exp_Sin", None)
                            if exp_Sin is None or exp_Sin.shape != Sin_b.shape:
                                exp_Sin = st["pc_exp_Sin"] = torch.zeros_like(
                                    Sin_b, device=dev, dtype=self.ema_dtype
                                )
                            exp_Sin.mul_(self.ema_beta2).add_(
                                Sin_b, alpha=(1.0 - self.ema_beta2)
                            )

                            A = exp_Sin.to(device=dev, dtype=torch.float32)
                            if self.ema_bias_correction:
                                denom2 = max(1.0 - (self.ema_beta2 ** step_i), self.ema_eps)
                                A.div_(denom2)

                            if self.finite_check_every and (
                                self._step_count % self.finite_check_every == 0
                            ):
                                if not torch.isfinite(A).all():
                                    raise RuntimeError(
                                        f"Non-finite Sin in {getattr(m, '_pc_name', '')}"
                                    )

                            tr = A.sum().clamp_min(0.0)
                            if self.damping_mode == "trace":
                                lam = (tr * self.damping).clamp_min(self.trace_floor_damping)
                                jitter = (tr * self.jitter_scale).clamp_min(self.trace_floor_jitter)
                            else:
                                lam = tr.new_tensor(self.damping).clamp_min(self.trace_floor_damping)
                                jitter = tr.new_tensor(self.jitter_scale).clamp_min(self.trace_floor_jitter)

                            A.add_(lam + jitter)

                            gW.copy_(exp_avg.div(denom1).to(device=gW.device, dtype=gW.dtype))
                            gW.mul_(A.reciprocal().to(device=gW.device, dtype=gW.dtype))
                            continue

                        B = exp_avg.transpose(0, 1).to(device=dev, dtype=torch.float32)
                        if self.ema_bias_correction:
                            B.div_(denom1)

                        exp_Sin = st.get("pc_exp_Sin", None)
                        if exp_Sin is None or exp_Sin.shape != Sin_b.shape:
                            exp_Sin = st["pc_exp_Sin"] = torch.zeros_like(
                                Sin_b, device=dev, dtype=self.ema_dtype
                            )
                        exp_Sin.mul_(self.ema_beta2).add_(
                            Sin_b, alpha=(1.0 - self.ema_beta2)
                        )

                        if exp_Sin.dtype == torch.float32 and exp_Sin.device == dev:
                            A = exp_Sin.clone()
                        else:
                            A = exp_Sin.to(device=dev, dtype=torch.float32)
                        if self.ema_bias_correction:
                            denom2 = max(1.0 - (self.ema_beta2 ** step_i), self.ema_eps)
                            A.div_(denom2)
                    else:
                        if kind == 1:
                            A = Sin_b.to(device=dev, dtype=torch.float32)

                            if self.finite_check_every and (
                                self._step_count % self.finite_check_every == 0
                            ):
                                if not torch.isfinite(A).all():
                                    raise RuntimeError(
                                        f"Non-finite Sin in {getattr(m, '_pc_name', '')}"
                                    )

                            tr = A.sum().clamp_min(0.0)
                            if self.damping_mode == "trace":
                                lam = (tr * self.damping).clamp_min(self.trace_floor_damping)
                                jitter = (tr * self.jitter_scale).clamp_min(self.trace_floor_jitter)
                            else:
                                lam = tr.new_tensor(self.damping).clamp_min(self.trace_floor_damping)
                                jitter = tr.new_tensor(self.jitter_scale).clamp_min(self.trace_floor_jitter)

                            A.add_(lam + jitter)
                            gW.mul_(A.reciprocal().to(device=gW.device, dtype=gW.dtype))
                            continue

                        B = gW.transpose(0, 1).to(device=dev, dtype=torch.float32)
                        if Sin_b.dtype == torch.float32:
                            A = Sin_b
                        else:
                            A = Sin_b.to(device=dev, dtype=torch.float32)

                    if self.finite_check_every and (self._step_count % self.finite_check_every == 0):
                        if not torch.isfinite(A).all():
                            raise RuntimeError(f"Non-finite Sin in {getattr(m, '_pc_name', '')}")

                    if kind == 3:
                        nb, bs, _ = A.shape
                        D_in = int(gW.shape[1])
                        Dp = int(nb * bs)

                        tr = A.diagonal(dim1=-2, dim2=-1).sum().clamp_min(0.0)
                        if self.damping_mode == "trace":
                            lam = (tr * self.damping).clamp_min(self.trace_floor_damping)
                            jitter = (tr * self.jitter_scale).clamp_min(self.trace_floor_jitter)
                        else:
                            lam = tr.new_tensor(self.damping).clamp_min(self.trace_floor_damping)
                            jitter = tr.new_tensor(self.jitter_scale).clamp_min(self.trace_floor_jitter)

                        A.diagonal(dim1=-2, dim2=-1).add_(lam)

                        key = ("linear", dev, int(nb), int(bs), int(B.shape[1]))
                        block_groups.setdefault(key, []).append((gW, A, B, D_in, Dp, jitter.to(dtype=A.dtype)))
                        continue

                    tr = torch.trace(A).clamp_min(0.0)

                    if self.damping_mode == "trace":
                        lam = (tr * self.damping).clamp_min(self.trace_floor_damping)
                        jitter = (tr * self.jitter_scale).clamp_min(self.trace_floor_jitter)
                    else:
                        lam = tr.new_tensor(self.damping).clamp_min(self.trace_floor_damping)
                        jitter = tr.new_tensor(self.jitter_scale).clamp_min(self.trace_floor_jitter)

                    A.diagonal().add_(lam)

                    Xsol, _, is_fallback = _safe_cholesky_solve(
                        A, B, jitter.to(dtype=A.dtype), self.max_backoff
                    )
                    if is_fallback or (Xsol is None):
                        continue

                    Gp = Xsol.transpose(0, 1).to(dtype=gW.dtype)
                    if Gp.device != gW.device:
                        Gp = Gp.to(gW.device)
                    gW.copy_(Gp)

            # Execute queued blockdiag groups.
            for key, items in block_groups.items():
                if not items:
                    continue
                orientation, _dev, nb, bs, d_out = key
                if len(items) == 1:
                    (gW, A, B, D_in, Dp, jitter) = items[0]
                    if Dp != B.shape[0]:
                        pad = Dp - int(B.shape[0])
                        if pad > 0:
                            B = F.pad(B, (0, 0, 0, pad))
                        else:
                            B = B[:Dp, :]
                    Bblk = B.reshape(nb, bs, -1)
                    Xblk, _, is_fallback = _safe_cholesky_solve_batched(
                        A, Bblk, jitter, self.max_backoff
                    )
                    if (not is_fallback) and (Xblk is not None):
                        Xfull = Xblk.reshape(Dp, -1)[:D_in, :]
                        if orientation == "gpt2conv1d":
                            gout = Xfull
                        else:
                            gout = Xfull.transpose(0, 1)
                        gW.copy_(gout.to(dtype=gW.dtype, device=gW.device))
                    continue

                gWs, As, Bs, D_ins, Dps, jitters = zip(*items)
                D_in0 = int(D_ins[0])
                Dp0 = int(Dps[0])
                assert all(int(x) == D_in0 for x in D_ins)
                assert all(int(x) == Dp0 for x in Dps)

                A_batch = torch.stack(As, dim=0)
                B_batch = []
                for B_i in Bs:
                    if Dp0 != B_i.shape[0]:
                        pad = Dp0 - int(B_i.shape[0])
                        if pad > 0:
                            B_i = F.pad(B_i, (0, 0, 0, pad))
                        else:
                            B_i = B_i[:Dp0, :]
                    B_batch.append(B_i.reshape(nb, bs, -1))
                B_batch = torch.stack(B_batch, dim=0)

                jitter_batch = torch.stack(jitters, dim=0).to(dtype=A_batch.dtype)
                X_batch, _, fallback = _safe_cholesky_solve_blockdiag_layers(
                    A_batch, B_batch, jitter_batch, self.max_backoff
                )
                if X_batch is None:
                    continue

                X_full = X_batch.reshape(len(items), Dp0, -1)[:, :D_in0, :]
                if orientation == "gpt2conv1d":
                    G_batch = X_full
                else:
                    G_batch = X_full.transpose(1, 2)
                if bool(fallback.any().item()):
                    for i, gW in enumerate(gWs):
                        if bool(fallback[i].item()):
                            continue
                        gW.copy_(G_batch[i].to(dtype=gW.dtype, device=gW.device))
                else:
                    for i, gW in enumerate(gWs):
                        gW.copy_(G_batch[i].to(dtype=gW.dtype, device=gW.device))

        finally:
            # Clear accumulated stats
            for m in self._hooks.layers:
                if hasattr(m, "_pc_xtx_sum") and torch.is_tensor(m._pc_xtx_sum):
                    m._pc_xtx_sum.zero_()
                if hasattr(m, "_pc_n_sum") and torch.is_tensor(m._pc_n_sum):
                    m._pc_n_sum.zero_()
                if hasattr(m, "_pc_cin_xtx_sum") and torch.is_tensor(m._pc_cin_xtx_sum):
                    m._pc_cin_xtx_sum.zero_()
                if hasattr(m, "_pc_cin_n_sum") and torch.is_tensor(m._pc_cin_n_sum):
                    m._pc_cin_n_sum.zero_()

        # Note: gradient clipping is handled externally by the training loop
        # (agent.py clips raw grads before optimizer.step). No internal clip here
        # to avoid double-clipping.
        self.base_optimizer.step()
        return loss

    def zero_grad(self, set_to_none=True):
        return self.base_optimizer.zero_grad(set_to_none=set_to_none)

    def close(self):
        self._hooks.close()

    def state_dict(self):
        sd = self.base_optimizer.state_dict()
        sd["pc_state"] = self._pc_state
        return sd

    def load_state_dict(self, state_dict):
        self._pc_state = state_dict.pop("pc_state", {})
        self.base_optimizer.load_state_dict(state_dict)
