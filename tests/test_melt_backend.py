"""Tests for the MELT backend helpers and (opt-in) CPU generation."""

import itertools
import os
from pathlib import Path

import numpy as np
import pytest

from meltchat.backends.base import BackendInputError
from meltchat.backends.melt import (
    FormatSpec,
    MELTBackend,
    audio_limits,
    check_length,
    merged_prompt_length,
    read_format,
    render_prompt,
)
from meltchat.config import apply_overrides, load_profile
from meltchat.conversation import GenerationParams, Turn

FONDUE_PROC = "/mnt/scratch-nyx/giuseppe/melt/outputs-fondue/Fondue/processor"
FONDUE_FORMAT = "/mnt/scratch-nyx/giuseppe/melt/outputs-fondue/Fondue/eval_format.yaml"
FONDUE_PROFILE = Path(__file__).parent.parent / "configs" / "models" / "fondue-55167.yaml"

SPEC = FormatSpec(True, "<|audio|>", FONDUE_FORMAT)
A = np.zeros(16000, dtype=np.float32)
B = np.full(8000, 0.25, dtype=np.float32)

needs_proc = pytest.mark.skipif(
    not Path(FONDUE_PROC).exists(), reason="Fondue processor dir not available"
)


@pytest.fixture(scope="module")
def proc():
    """Load the real Fondue processor (tokenizer + feature extractor only)."""
    from melt.modeling import MELTProcessor

    return MELTProcessor.from_pretrained(FONDUE_PROC)


@pytest.fixture(scope="module")
def tok(proc):
    """Return the Fondue tokenizer from the real processor."""
    return proc.tokenizer


def _unloaded_backend(**attrs: object) -> MELTBackend:
    """Build a MELTBackend without loading a model, for pure-method tests."""
    backend = object.__new__(MELTBackend)
    backend.profile = attrs.pop("profile", {})
    for key, value in attrs.items():
        setattr(backend, key, value)
    return backend


# --- format reading -------------------------------------------------------


def test_read_fondue_format() -> None:
    """The Fondue eval format reads as chat-templated with <|audio|>."""
    if not Path(FONDUE_FORMAT).exists():
        pytest.skip("Fondue eval format not available")
    spec = read_format(FONDUE_FORMAT)
    assert spec.apply_chat_template is True and spec.audio_token == "<|audio|>"


def test_read_format_missing_file_names_format_config(tmp_path: Path) -> None:
    """A missing format file raises FileNotFoundError naming format_config."""
    with pytest.raises(FileNotFoundError, match="format_config"):
        read_format(tmp_path / "nope.yaml")


def test_read_format_requires_audio_token(tmp_path: Path) -> None:
    """A format without model.decoder.audio_token is refused (no default)."""
    path = tmp_path / "fmt.yaml"
    path.write_text("data:\n  apply_chat_template: true\nmodel:\n  decoder: {}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="audio_token"):
        read_format(path)


def test_read_format_requires_apply_chat_template(tmp_path: Path) -> None:
    """A format without data.apply_chat_template is refused (no default)."""
    path = tmp_path / "fmt.yaml"
    path.write_text('model:\n  decoder:\n    audio_token: "<|audio|>"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="apply_chat_template"):
        read_format(path)


# --- prompt rendering ------------------------------------------------------


@needs_proc
def test_single_turn_matches_training_format(tok: object) -> None:
    """One user turn with audio renders exactly as training rendered it."""
    prompt, clips = render_prompt(
        [Turn("user", "Transcribe the following English audio:", [A])], SPEC, tok
    )
    assert prompt == (
        "<|im_start|>user\nTranscribe the following English audio: <|audio|><|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    assert len(clips) == 1 and clips[0] is A


@needs_proc
def test_multi_turn_audio_in_turns_1_and_3(tok: object) -> None:
    """Audio in turns 1 and 3 yields two tokens and both clips, in order."""
    turns = [
        Turn("user", "Transcribe the following English audio:", [A]),
        Turn("assistant", "hello"),
        Turn("user", "And this one?", [B]),
    ]
    prompt, clips = render_prompt(turns, SPEC, tok)
    assert prompt.count("<|audio|>") == 2 and prompt.endswith("<|im_start|>assistant\n")
    assert "<|im_start|>assistant\nhello<|im_end|>" in prompt
    assert clips[0] is A and clips[1] is B


@needs_proc
def test_audio_only_turn_renders_token_alone(tok: object) -> None:
    """An audio-only user turn has content exactly the audio token."""
    prompt, clips = render_prompt([Turn("user", "", [A])], SPEC, tok)
    assert prompt == "<|im_start|>user\n<|audio|><|im_end|>\n<|im_start|>assistant\n"
    assert clips == [A]


@needs_proc
def test_system_turn_rendered_first(tok: object) -> None:
    """A system turn is rendered before the user turn."""
    prompt, _clips = render_prompt(
        [Turn("system", "Be brief."), Turn("user", "hi", [A])], SPEC, tok
    )
    assert prompt.startswith("<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\n")
    assert "<|im_start|>assistant\n" in prompt


@needs_proc
def test_no_chat_template_uses_last_user_turn_only(tok: object) -> None:
    """Without a chat template only the last user turn (raw) is sent."""
    spec = FormatSpec(False, "<|audio|>", "x")
    prompt, clips = render_prompt(
        [Turn("user", "a", [A]), Turn("assistant", "b"), Turn("user", "c", [B])], spec, tok
    )
    assert prompt == "c <|audio|>" and clips == [B]


@needs_proc
def test_text_only_turn_renders_chatml_without_audio(tok: object) -> None:
    """A no-audio conversation renders plain ChatML and no audio tokens."""
    turns = [
        Turn("system", "You are helpful."),
        Turn("user", "Hello"),
        Turn("assistant", "Hi"),
        Turn("user", "How are you?"),
    ]
    prompt, clips = render_prompt(turns, SPEC, tok)
    assert clips == []
    assert "<|audio|>" not in prompt
    assert prompt == (
        "<|im_start|>system\nYou are helpful.<|im_end|>\n"
        "<|im_start|>user\nHello<|im_end|>\n"
        "<|im_start|>assistant\nHi<|im_end|>\n"
        "<|im_start|>user\nHow are you?<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


@needs_proc
def test_processor_receives_audio_in_order(tok: object, proc: object) -> None:
    """The processor gets audio=[[A, B]] for turns 1 and 3, in order."""
    turns = [
        Turn("user", "Transcribe:", [A]),
        Turn("assistant", "hello"),
        Turn("user", "And this one?", [B]),
    ]
    prompt, clips = render_prompt(turns, SPEC, tok)
    assert prompt.count("<|audio|>") == 2
    inputs = proc(text=[prompt], audio=[clips], sampling_rate=16000, return_tensors="pt")
    # Per-clip mel-frame lengths from the processor, in clip order (1 s, 0.5 s).
    assert inputs["audio_lengths"].tolist() == [[100, 50]]
    assert int(inputs["features_attention_mask"].sum()) == 150


# --- length accounting -----------------------------------------------------


def test_check_length_overflow_message() -> None:
    """An over-limit prompt raises BackendInputError hinting to clear."""
    with pytest.raises(BackendInputError, match="clear the conversation"):
        check_length(4000, 256, 4096)


def test_check_length_at_limit_passes() -> None:
    """A prompt exactly filling the limit (with new tokens) passes."""
    check_length(3840, 256, 4096)


def test_merged_prompt_length_counts_audio_frames() -> None:
    """Merged length drops audio placeholders and adds encoder frames."""
    # 5 text ids + 2 audio placeholders; 20 merged audio frames replace the 2.
    assert merged_prompt_length([1, 3, 128000, 4, 128000], 128000, 20) == 23
    assert merged_prompt_length([1, 2, 3], 128000, 0) == 3


@needs_proc
def test_sampling_rate_and_limit_from_processor(proc: object) -> None:
    """Sampling rate and clip limit come from the feature extractor."""
    sampling_rate, max_seconds = audio_limits(proc)
    assert sampling_rate == 16000
    assert max_seconds == 30.0
    fe = proc.feature_extractor  # type: ignore[attr-defined]
    assert sampling_rate == int(fe.sampling_rate)
    assert max_seconds == fe.n_samples / fe.sampling_rate


# --- backend metadata (no model load) --------------------------------------


def test_presets_cover_transcribe_and_translate() -> None:
    """Presets include transcribe (5 langs) and translate (3 langs) prompts."""
    backend = _unloaded_backend(profile={})
    texts = [p.text for p in backend.presets()]
    for lang in ("English", "Italian", "German", "French", "Spanish"):
        assert any(t == f"Transcribe the following {lang} audio:" for t in texts)
    for lang in ("English", "Italian", "German"):
        assert any(t == f"Translate the following audio into {lang}:" for t in texts)
    assert all("<|audio|>" not in label for label in (p.label for p in backend.presets()))


def test_describe_and_notice_fondue() -> None:
    """describe() names checkpoint/device/dtype; notice() warns for Fondue."""
    backend = _unloaded_backend(
        profile={"checkpoint": "/some/Fondue-55167"},
        checkpoint="/some/Fondue-55167",
        device="cpu",
        dtype="bfloat16",
        format_spec=SPEC,
    )
    assert backend.describe() == "melt · Fondue-55167 · cpu · bfloat16"
    assert "single-turn" in backend.notice()


def test_notice_history_not_sent_without_chat_template() -> None:
    """With apply_chat_template=false the notice says history is not sent."""
    backend = _unloaded_backend(
        profile={"checkpoint": "/some/other-ckpt"},
        checkpoint="/some/other-ckpt",
        device="cpu",
        dtype="bfloat16",
        format_spec=FormatSpec(False, "<|audio|>", "x"),
    )
    assert "history is not sent to this checkpoint" in backend.notice()


def test_generate_overflow_raises_before_model_call() -> None:
    """generate() pre-checks merged length and never calls the model."""
    import torch

    calls: list = []

    class FakeStack:
        """Fake audio stack reporting a huge output length."""

        def _get_output_features_shape(self, input_features, features_attention_mask=None):
            """Return a shape/mask claiming 5000 audio frames."""
            import torch

            return (1, 5000, 4), torch.ones((1, 5000), dtype=torch.long)

    class FakeModel:
        """Fake model recording whether generate() was called."""

        dtype = torch.float32

        class _Cfg:
            """Decoder config with a tiny context limit."""

            class text_decoder_config:
                """Tiny decoder limit."""

                max_position_embeddings = 64

        config = _Cfg()
        audio_stack = FakeStack()

        def generate(self, **kwargs):
            """Record the call; must never happen on overflow."""
            calls.append(kwargs)
            raise AssertionError("model.generate must not be called")

    seen: dict = {}

    class FakeProcessor:
        """Fake processor returning a short prompt with two audio tokens."""

        def __call__(self, text=None, audio=None, sampling_rate=None, return_tensors=None):
            """Record the batched audio/text and return minimal tensors."""
            import torch

            # Batched contract: audio=[[A, B]] for turns 1 and 3, in order.
            assert audio is not None and len(audio) == 1
            assert audio[0][0] is A and audio[0][1] is B
            seen["text"] = text
            seen["audio"] = audio
            return {
                "input_ids": torch.tensor([[128000, 1, 128000, 2]]),
                "attention_mask": torch.ones((1, 4), dtype=torch.long),
                "input_features": torch.zeros((1, 10, 4)),
                "features_attention_mask": torch.ones((1, 10), dtype=torch.long),
            }

        tokenizer = _FakeTokenizer()

    backend = _unloaded_backend(
        profile={},
        checkpoint="ckpt",
        device="cpu",
        dtype="float32",
        format_spec=SPEC,
        sampling_rate=16000,
        max_audio_seconds=30.0,
        model=FakeModel(),
        processor=FakeProcessor(),
        _max_position_embeddings=64,
    )
    turns = [
        Turn("user", "Transcribe:", [A]),
        Turn("assistant", "hello"),
        Turn("user", "And this one?", [B]),
    ]
    with pytest.raises(BackendInputError, match="clear the conversation"):
        list(backend.generate(turns, GenerationParams(max_new_tokens=8)))
    assert calls == []
    # The processor was handed both clips, in prompt order, before the check.
    assert seen["audio"][0][0] is A and seen["audio"][0][1] is B
    assert seen["text"][0].count("<|audio|>") == 2


class _FakeTokenizer:
    """Minimal tokenizer with a ChatML apply_chat_template for render tests."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        """Render ChatML like the Fondue template (trimmed content)."""
        out = "".join(
            f"<|im_start|>{m['role']}\n{m['content'].strip()}<|im_end|>\n" for m in messages
        )
        return out + "<|im_start|>assistant\n" if add_generation_prompt else out

    def decode(self, ids, **kwargs):
        """Decode fake ids as latin-1 characters (104 -> 'h', 105 -> 'i')."""
        return "".join(chr(int(i)) for i in ids)


class _FakeTextProcessor:
    """Fake processor for text-only generate() tests: fixed short prompt."""

    def __init__(self) -> None:
        """Attach the fake tokenizer."""
        self.tokenizer = _FakeTokenizer()

    def __call__(self, text=None, audio=None, sampling_rate=None, return_tensors=None):
        """Return a two-token prompt with no audio features."""
        import torch

        assert audio is None
        return {
            "input_ids": torch.tensor([[1, 2]]),
            "attention_mask": torch.ones((1, 2), dtype=torch.long),
        }

    def batch_decode(self, generated, skip_special_tokens=True):
        """Return the canned reply for the beam-search path."""
        return ["hi"]


def _text_only_backend(model: object) -> MELTBackend:
    """Build an unloaded MELTBackend wired to a fake model/processor pair."""
    return _unloaded_backend(
        profile={},
        checkpoint="ckpt",
        device="cpu",
        dtype="float32",
        format_spec=SPEC,
        sampling_rate=16000,
        max_audio_seconds=30.0,
        model=model,
        processor=_FakeTextProcessor(),
        _max_position_embeddings=4096,
    )


def test_generate_text_only_sends_no_audio_features() -> None:
    """generate() on a no-audio turn passes no audio features to the model."""
    from types import SimpleNamespace

    import torch

    seen: dict = {}

    class FakeModel:
        """Fake model capturing the kwargs generate() passes to it."""

        dtype = torch.float32
        config = SimpleNamespace(audio_token_id=128000)

        def generate(self, **kwargs):
            """Record generate kwargs and return canned token ids."""
            seen.update(kwargs)
            return torch.tensor([[104, 105]])

    backend = _text_only_backend(FakeModel())
    chunks = list(
        backend.generate([Turn("user", "Hello")], GenerationParams(max_new_tokens=8, num_beams=2))
    )
    assert chunks == ["hi"]
    assert seen["input_features"] is None
    assert seen["features_attention_mask"] is None


def test_generate_streamed_yields_cumulative_text() -> None:
    """The streamed path yields cumulative text from the streamer thread."""
    from types import SimpleNamespace

    import torch

    class FakeStreamModel:
        """Fake model that drives a real TextIteratorStreamer with token tensors."""

        dtype = torch.float32
        config = SimpleNamespace(audio_token_id=128000)

        def generate(self, streamer=None, **kwargs):
            """Push a prompt batch (skipped) then 'hi', then end the stream."""
            streamer.put(torch.tensor([[1, 2]]))
            streamer.put(torch.tensor([[104, 105]]))
            streamer.end()
            return torch.tensor([[104, 105]])

    backend = _text_only_backend(FakeStreamModel())
    chunks = list(
        backend.generate([Turn("user", "hi")], GenerationParams(max_new_tokens=8, seed=7))
    )
    assert chunks and chunks[-1] == "hi"
    for prev, cur in itertools.pairwise(chunks):
        assert cur.startswith(prev)


def test_generate_beams_yields_once_without_streamer() -> None:
    """With num_beams > 1 there is no streamer; the reply is yielded once."""
    from types import SimpleNamespace

    import torch

    class FakeBeamModel:
        """Fake model recording that no streamer was passed."""

        dtype = torch.float32
        config = SimpleNamespace(audio_token_id=128000)

        def generate(self, **kwargs):
            """Return canned token ids; fail if a streamer sneaks in."""
            assert "streamer" not in kwargs
            assert kwargs.get("num_beams") == 2
            return torch.tensor([[104, 105]])

    backend = _text_only_backend(FakeBeamModel())
    chunks = list(
        backend.generate([Turn("user", "hi")], GenerationParams(max_new_tokens=8, num_beams=2))
    )
    assert chunks == ["hi"]


def test_generate_unrelated_index_error_propagates() -> None:
    """An unrelated IndexError propagates unchanged, not as a context overflow."""
    from types import SimpleNamespace

    import torch

    class FakeBrokenModel:
        """Fake model raising a generic indexing bug from generate()."""

        dtype = torch.float32
        config = SimpleNamespace(audio_token_id=128000)

        def generate(self, **kwargs):
            """Raise a generic tuple-indexing bug."""
            raise IndexError("tuple index out of range")

    backend = _text_only_backend(FakeBrokenModel())
    with pytest.raises(IndexError, match="tuple index out of range"):
        list(backend.generate([Turn("user", "hi")], GenerationParams(max_new_tokens=8, num_beams=2)))


def test_generate_overflow_index_error_converts_to_clear_hint() -> None:
    """A position-embedding IndexError becomes BackendInputError with the clear hint."""
    from types import SimpleNamespace

    import torch

    class FakeOverflowModel:
        """Fake model raising a PyTorch position-embedding overflow."""

        dtype = torch.float32
        config = SimpleNamespace(audio_token_id=128000)

        def generate(self, **kwargs):
            """Raise an embedding index-out-of-range at a position."""
            raise IndexError("index out of range in self at position 5000")

    backend = _text_only_backend(FakeOverflowModel())
    with pytest.raises(BackendInputError, match="clear the conversation"):
        list(backend.generate([Turn("user", "hi")], GenerationParams(max_new_tokens=8, num_beams=2)))


# --- opt-in CPU integration -------------------------------------------------


@pytest.mark.skipif(
    os.environ.get("MELTCHAT_CPU_MODEL") != "1",
    reason="set MELTCHAT_CPU_MODEL=1 to run the CPU model integration test",
)
def test_cpu_integration_generate_text_only() -> None:
    """Load Fondue on CPU and generate a short text-only reply."""
    profile = load_profile(FONDUE_PROFILE, None)
    profile = apply_overrides(profile, {"device": "cpu", "dtype": "float32", "attn_implementation": "sdpa"})
    backend = _load(profile)
    chunks = list(
        backend.generate([Turn("user", "Hello, how are you?")], GenerationParams(max_new_tokens=8))
    )
    assert chunks and chunks[-1].strip()
    for prev, cur in itertools.pairwise(chunks):
        assert cur.startswith(prev)


@pytest.mark.skipif(
    os.environ.get("MELTCHAT_CPU_MODEL") != "1",
    reason="set MELTCHAT_CPU_MODEL=1 to run the CPU model integration test",
)
def test_cpu_integration_generate() -> None:
    """Load Fondue on CPU and generate a short reply to a 2 s tone."""
    profile = load_profile(FONDUE_PROFILE, None)
    profile = apply_overrides(
        profile, {"device": "cpu", "dtype": "float32", "attn_implementation": "sdpa"}
    )
    backend = _load(profile)
    tone = (0.1 * np.sin(2 * np.pi * 440 * np.arange(32000) / 16000)).astype(np.float32)
    chunks = list(
        backend.generate(
            [Turn("user", "Transcribe the following English audio:", [tone])],
            GenerationParams(max_new_tokens=8),
        )
    )
    assert chunks and chunks[-1].strip()
    for prev, cur in itertools.pairwise(chunks):
        assert cur.startswith(prev)


def _load(profile: dict) -> MELTBackend:
    """Instantiate the MELT backend from a profile dict."""
    from meltchat.backends import load_backend

    backend = load_backend("melt", profile)
    assert isinstance(backend, MELTBackend)
    return backend


def test_generate_multiple_audio_clips_encodes_each_clip_and_merges_them() -> None:
    """Multiple clips are encoded separately with per-clip lengths and merged before generation."""
    from types import SimpleNamespace

    import torch

    clip_a = np.zeros(160, dtype=np.float32)
    clip_b = np.ones(160, dtype=np.float32)
    audio_token_id = 128000
    seen: dict[str, object] = {"encoded": []}

    class FakeStack:
        """Fake audio stack reporting a small output shape/mask."""

        def _get_output_features_shape(self, input_features, features_attention_mask=None):
            """Return a small shape/mask for the pre-generation length check."""
            return (1, 4, 4), torch.ones((1, 4), dtype=torch.long)

    class FakeModel:
        """Fake model with audio encoding, merging and generation hooks."""

        dtype = torch.float32
        config = SimpleNamespace(audio_token_id=audio_token_id)
        audio_stack = FakeStack()

        def _get_audio_embeddings(
            self,
            input_features,
            features_attention_mask,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True,
            **kwargs: object,
        ):
            """Encode one clip, tagging hidden states with its feature value."""
            value = float(input_features[0, 0, 0].item())
            seen["encoded"].append(value)  # type: ignore[union-attr]
            hidden = torch.full((1, 2, 4), value)
            mask = torch.ones((1, 2), dtype=torch.long)
            lengths = torch.tensor([[2]], dtype=torch.long)
            return hidden, mask, lengths, None

        def _get_text_embeddings(self, input_ids):
            """Return zero text embeddings of the right shape."""
            return torch.zeros((1, input_ids.shape[1], 4))

        def _merge_embeddings(self, **kwargs: object):
            """Record the merge inputs and return merged embeds/mask."""
            seen["merge"] = kwargs
            ids = kwargs["input_ids"]
            lengths = kwargs["audio_lengths"]
            total = ids.shape[1] + int(lengths.sum().item())
            return torch.ones((1, total, 4)), torch.ones((1, total), dtype=torch.long), None

        def generate(self, **kwargs: object):
            """Record generation kwargs and return canned ids."""
            seen["generate"] = kwargs
            return torch.tensor([[104, 105]])

    class FakeProcessor:
        """Fake processor distinguishing the full prompt from one-clip calls."""

        tokenizer = _FakeTokenizer()

        def __call__(self, text=None, audio=None, sampling_rate=None, return_tensors=None):
            """Return full-prompt inputs or per-clip audio features."""
            if text == [SPEC.audio_token]:
                clip = audio[0][0]
                value = 1.0 if clip is clip_a else 2.0
                return {
                    "input_ids": torch.tensor([[audio_token_id]]),
                    "attention_mask": torch.ones((1, 1), dtype=torch.long),
                    "input_features": torch.full((1, 2, 4), value),
                    "features_attention_mask": torch.ones((1, 2), dtype=torch.long),
                }
            assert audio is not None and len(audio) == 1
            assert audio[0][0] is clip_a and audio[0][1] is clip_b
            return {
                "input_ids": torch.tensor([[1, audio_token_id, 2, audio_token_id, 3]]),
                "attention_mask": torch.ones((1, 5), dtype=torch.long),
                "input_features": torch.zeros((1, 4, 4)),
                "features_attention_mask": torch.ones((1, 4), dtype=torch.long),
            }

        def batch_decode(self, generated, skip_special_tokens=True):
            """Return the canned beam-search reply."""
            return ["ok"]

    backend = _unloaded_backend(
        profile={},
        checkpoint="ckpt",
        device="cpu",
        dtype="float32",
        format_spec=SPEC,
        sampling_rate=16000,
        max_audio_seconds=30.0,
        model=FakeModel(),
        processor=FakeProcessor(),
        _max_position_embeddings=64,
    )
    turns = [
        Turn("user", "Transcribe:", [clip_a]),
        Turn("assistant", "hello"),
        Turn("user", "And this one?", [clip_b]),
    ]
    chunks = list(backend.generate(turns, GenerationParams(max_new_tokens=4, num_beams=2)))
    assert chunks == ["ok"]
    assert seen["encoded"] == [1.0, 2.0]
    merge = seen["merge"]
    assert merge["audio_lengths"].tolist() == [[2, 2]]
    assert merge["encoder_hidden_states"][0, 0, 0].item() == 1.0
    assert merge["encoder_hidden_states"][0, 2, 0].item() == 2.0
    assert merge["attention_mask"].shape == (1, 5)
    generate = seen["generate"]
    assert "inputs_embeds" in generate
    assert generate.get("input_features") is None
    assert generate["attention_mask"].shape == (1, 9)


def test_generate_unrelated_bounds_index_error_propagates() -> None:
    """A shape/indexing IndexError is not mislabeled as a context overflow."""
    from types import SimpleNamespace

    import torch

    class FakeShapeErrorModel:
        """Fake model raising a dimension-bound indexing error."""

        dtype = torch.float32
        config = SimpleNamespace(audio_token_id=128000)

        def generate(self, **kwargs: object):
            """Raise a shape error whose wording contains 'out of bounds'."""
            raise IndexError("index 1 is out of bounds for dimension 1 with size 1")

    backend = _text_only_backend(FakeShapeErrorModel())
    with pytest.raises(IndexError, match="out of bounds"):
        list(backend.generate([Turn("user", "hi")], GenerationParams(max_new_tokens=4, num_beams=2)))


@pytest.mark.skipif(
    os.environ.get("MELTCHAT_CPU_MODEL") != "1",
    reason="set MELTCHAT_CPU_MODEL=1 to run the CPU model integration test",
)
def test_cpu_integration_generate_multi_turn_audio() -> None:
    """Load Fondue on CPU and generate a reply for a two-turn audio conversation."""
    profile = load_profile(FONDUE_PROFILE, None)
    profile = apply_overrides(profile, {"device": "cpu", "dtype": "float32", "attn_implementation": "sdpa"})
    backend = _load(profile)
    tone_a = (0.1 * np.sin(2 * np.pi * 440 * np.arange(8000) / 16000)).astype(np.float32)
    tone_b = (0.1 * np.sin(2 * np.pi * 660 * np.arange(4000) / 16000)).astype(np.float32)
    turns = [
        Turn("user", "Transcribe the following English audio:", [tone_a]),
        Turn("assistant", "hello"),
        Turn("user", "And this one?", [tone_b]),
    ]
    chunks = list(backend.generate(turns, GenerationParams(max_new_tokens=4)))
    assert chunks and chunks[-1].strip()
    for prev, cur in itertools.pairwise(chunks):
        assert cur.startswith(prev)
