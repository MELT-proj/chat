"""Tests for neutral conversation / generation types."""

from meltchat.conversation import GenerationParams


def test_greedy_kwargs_omit_sampling_keys() -> None:
    """Greedy decoding kwargs must omit sampling keys."""
    kw = GenerationParams().to_hf_kwargs()
    assert kw == {"max_new_tokens": 256, "do_sample": False, "repetition_penalty": 1.0, "num_beams": 1}


def test_sampling_kwargs_include_sampling_keys() -> None:
    """Sampling kwargs include temperature/top_p/top_k, never seed."""
    kw = GenerationParams(do_sample=True, temperature=0.3, top_p=0.8, top_k=10).to_hf_kwargs()
    assert kw["do_sample"] is True and kw["temperature"] == 0.3 and kw["top_p"] == 0.8 and kw["top_k"] == 10
    assert "seed" not in kw
