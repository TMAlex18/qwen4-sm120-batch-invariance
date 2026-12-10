# SPDX-License-Identifier: Apache-2.0
"""Explicit fixed-row FLA gated RMSNorm for the Qwen4 SM120 BI experiment."""
import torch

from vllm.third_party.flash_linear_attention.ops.layernorm_guard import (
    layer_norm_fwd_kernel,
)


def fixed_gdn_rmsnorm(x, z, weight, eps, *, group_size, norm_before_gate, activation):
    """Preserve the installed singleton FLA arithmetic with a fixed one-row tile."""
    if (
        x.ndim != 3 or x.shape[1:] != (32, 128) or z.shape != x.shape
        or x.dtype != torch.bfloat16 or z.dtype != x.dtype
        or weight.shape != (128,) or weight.dtype != x.dtype
        or not x.is_cuda or z.device != x.device or weight.device != x.device
        or group_size is not None or not norm_before_gate
        or activation != "sigmoid" or eps != 1e-6
    ):
        raise ValueError("Unsupported experimental Qwen4 BI gated RMSNorm inputs")
    shape = x.shape
    if x.numel() == 0:
        return torch.empty_like(x)
    x = x.reshape(-1, 128).contiguous()
    z = z.reshape(-1, 128).contiguous()
    weight = weight.contiguous()
    out = torch.empty_like(x)
    rstd = torch.empty((x.shape[0],), dtype=torch.float32, device=x.device)
    layer_norm_fwd_kernel[(x.shape[0], 1)](
        x, out, weight, None, z, None, rstd,
        x.stride(0), out.stride(0), z.stride(0), 128,
        x.shape[0], 128, eps,
        BLOCK_N=128, ROWS_PER_BLOCK=1, HAS_BIAS=False, HAS_Z=True,
        NORM_BEFORE_GATE=True, IS_RMS_NORM=True, ACTIVATION="sigmoid",
        num_warps=1,
    )
    return out.reshape(shape)
