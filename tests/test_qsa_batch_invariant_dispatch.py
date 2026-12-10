import pytest

from vllm.models.qwen4_exp.nvidia.ops import qsa


@pytest.mark.parametrize("use_prefill_config", [False, True])
@pytest.mark.parametrize("is_fp8", [False, True])
def test_qsa_split_dispatch_is_independent_of_batch_rows(monkeypatch, use_prefill_config, is_fp8):
    # Exercise the SM120 tuning table without requiring a particular GPU.
    monkeypatch.setattr(qsa, "_is_sm120", lambda: True)
    monkeypatch.setattr(qsa, "_is_sm90", lambda: False)
    monkeypatch.setattr(qsa, "_is_sm100", lambda: False)
    monkeypatch.setattr(qsa, "_is_sm80", lambda: False)
    monkeypatch.setattr(qsa.envs, "VLLM_BATCH_INVARIANT", True)
    rows = [1, 2, 4, 8, 16, 32, 45, 64, 128, 256, 512]
    configs = [
        qsa._select_config(n, 2, use_prefill_config, 2049, is_fp8)
        for n in rows
    ]
    assert all(config == configs[0] for config in configs), list(zip(rows, configs))


def test_qsa_dispatch_preserves_default_tuning_when_bi_is_off(monkeypatch):
    monkeypatch.setattr(qsa, "_is_sm120", lambda: True)
    monkeypatch.setattr(qsa, "_is_sm90", lambda: False)
    monkeypatch.setattr(qsa, "_is_sm100", lambda: False)
    monkeypatch.setattr(qsa, "_is_sm80", lambda: False)
    monkeypatch.setattr(qsa.envs, "VLLM_BATCH_INVARIANT", False)
    small = qsa._select_config(32, 2, True, 2049, False)
    large = qsa._select_config(45, 2, True, 2049, False)
    assert small != large
