# SPDX-License-Identifier: Apache-2.0
"""Reference deterministic Qwen4 indexer selection for bounded FP8 score rows.

Select the largest scores, breaking ties by the lowest logical compressed
block ID. Return selected IDs in ascending logical order, with -1 padding.
This intentionally uses stable sorting, not the production performance path.
"""
import torch


def canonical_qsa_topk(logits, visible_blocks, block_indices, block_topk=512):
    if (
        logits.ndim != 2 or logits.dtype != torch.float32
        or visible_blocks.shape != (logits.shape[0],)
        or visible_blocks.dtype != torch.int32
        or block_indices.shape != (logits.shape[0], block_topk)
        or block_indices.dtype != torch.int32
        or logits.device != visible_blocks.device
        or logits.device != block_indices.device
        or block_topk != 512
        or not 0 < logits.shape[1] <= 18 * 272
    ):
        raise ValueError("Unsupported experimental Qwen4 canonical top-k geometry")
    rows, width = logits.shape
    ids = torch.arange(width, device=logits.device, dtype=torch.int64)
    valid = ids[None, :] < visible_blocks[:, None]
    if width <= block_topk:
        selected = ids[None, :].expand(rows, -1)
    else:
        # Invalid columns are never scored by the paged kernels. Mask them
        # explicitly before sorting; the valid score domain is finite FP32.
        masked = torch.where(valid, logits, -torch.inf)
        selected = torch.argsort(masked, dim=-1, descending=True,
                                 stable=True)[:, :block_topk]
    # An under-budget row keeps all visible groups even when a companion
    # requires a larger physical score width. Sentinel IDs sort to the end.
    selected = torch.where(selected < visible_blocks[:, None], selected, width)
    selected = torch.sort(selected, dim=-1).values
    selected = torch.where(selected < width, selected, -1)
    block_indices.fill_(-1)
    block_indices[:, :selected.shape[1]].copy_(selected)
