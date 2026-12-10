# SPDX-License-Identifier: Apache-2.0
"""Experimental, deliberately constrained Qwen4 SM120 BI policy.

This module contains no device imports, so scheduler policy can be tested on CPU.
"""
CHUNK = 64


def enabled(config):
    extra = getattr(config, "additional_config", None)
    return isinstance(extra, dict) and extra.get("qwen4_sm120_bi") is True


def require_config(config, global_bi):
    """Fail closed for modes outside the first integration experiment."""
    if not enabled(config):
        return False
    model, cache, sched, parallel = (
        config.model_config, config.cache_config, config.scheduler_config, config.parallel_config
    )
    text = model.hf_text_config
    checks = (
        (global_bi, "VLLM_BATCH_INVARIANT=1 is required"),
        (type(text).__name__ == "Qwen4ExpTextConfig", "Qwen4ExpTextConfig is required"),
        (str(model.dtype) == "torch.bfloat16", "BF16 model dtype is required"),
        (getattr(text, "linear_num_key_heads", None) == 16
         and getattr(text, "linear_num_value_heads", None) == 32
         and getattr(text, "linear_key_head_dim", None) == 128
         and getattr(text, "linear_value_head_dim", None) == 128
         and getattr(text, "linear_conv_kernel_dim", None) == 4
         and not getattr(text, "linear_allow_neg_eigval", False), "untested GDN geometry"),
        (model.enforce_eager, "Eager mode is required"),
        (config.quant_config is None, "quantized weights are unsupported"),
        (model.runner_type == "generate" and not model.is_encoder_decoder, "text generation only"),
        (cache.cache_dtype in ("auto", "bfloat16"), "BF16 main KV is required"),
        (not cache.enable_prefix_caching, "prefix caching is unsupported"),
        (not cache.use_replayssm and not cache.use_kda_recoverssm, "ReplaySSM/RecoverSSM are unsupported"),
        (config.speculative_config is None, "speculative decoding is unsupported"),
        (config.kv_transfer_config is None and config.ec_transfer_config is None, "KV/EC transfer is unsupported"),
        (config.lora_config is None, "LoRA is unsupported"),
        (not sched.async_scheduling, "async scheduling is unsupported"),
        (parallel.tensor_parallel_size == parallel.pipeline_parallel_size == parallel.data_parallel_size == 1,
         "only single-device TP/PP/DP=1 is supported"),
        (getattr(parallel, "prefill_context_parallel_size", 1) == 1
         and getattr(parallel, "decode_context_parallel_size", 1) == 1, "context parallelism is unsupported"),
        (sched.max_num_batched_tokens >= CHUNK + 1
         and (sched.max_num_scheduled_tokens is None or sched.max_num_scheduled_tokens >= CHUNK + 1),
         "token budget must be at least 65"),
        (sched.long_prefill_token_threshold == 0 or sched.long_prefill_token_threshold >= CHUNK + 1,
         "long-prefill cap must be zero or at least 65"),
    )
    for ok, reason in checks:
        if not ok:
            raise ValueError("Experimental Qwen4 SM120 BI: " + reason)
    requested = config.additional_config.get("gdn_prefill_backend", "auto")
    if requested not in ("auto", "triton"):
        raise ValueError("Experimental Qwen4 SM120 BI requires the Triton GDN backend")
    return True


def limit_prefill(computed, prompt_length, proposed):
    """Bound a fresh prompt's chunk; never send a one-token resumed prefill.

    Non-final chunks are multiples of 64, and final chunks may have any
    length except 1 when a previous prefill chunk already exists.
    """
    if min(computed, prompt_length, proposed) < 0:
        raise ValueError("negative scheduler counter")
    if computed >= prompt_length or proposed == 0:
        return proposed
    if computed % CHUNK:
        raise RuntimeError("BI prefill resumed at an unaligned position")
    remaining = prompt_length - computed
    if computed and remaining == 1:
        raise RuntimeError("BI prefill resumed with a single-token tail")
    if proposed >= remaining:
        return remaining
    cut = proposed // CHUNK * CHUNK
    if remaining - cut == 1:
        cut = max(0, cut - CHUNK)
    return cut
