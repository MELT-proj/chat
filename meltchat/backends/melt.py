"""The MELT (Fondue) backend: the only module that may import the model stack.

Heavy imports (``torch``, ``transformers``, ``melt``) happen inside
``MELTBackend.__init__`` / ``generate`` so importing this module -- and with it
the backend registry -- stays cheap and torch-free. The pure helpers
(``read_format``, ``render_prompt``, ``check_length``) need only ``yaml`` and
``numpy``.
"""

import threading
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from queue import Empty as QueueEmpty

import numpy as np
import yaml

from meltchat.backends.base import Backend, BackendInputError
from meltchat.conversation import GenerationParams, Preset, Turn

_OVERFLOW_HINT = (
    "prompt is too long for this model: clear the conversation and try again "
    "with a shorter one"
)
_OVERFLOW_KEYWORDS = (
    "max_position",
    "position embedding",
    "position ids",
    "context length",
    "sequence length",
    "too long",
    "exceeds",
    "exceed",
)
# IndexError messages that specifically look like a position-embedding /
# context overflow (e.g. PyTorch's embedding lookup failing), as opposed to a
# generic Python indexing bug such as ``tuple index out of range``.
_INDEX_OVERFLOW_KEYWORDS = (
    "position",
    "index out of range in self",
)


@dataclass(frozen=True)
class FormatSpec:
    """How a checkpoint expects its inputs to be formatted.

    Attributes:
        apply_chat_template: Whether samples were wrapped in a chat turn.
        audio_token: Placeholder token one per audio clip, appended after text.
        source: Where this spec was read from.
    """

    apply_chat_template: bool
    audio_token: str
    source: str


def read_format(path: str | Path) -> FormatSpec:
    """Read ``data.apply_chat_template`` and ``model.decoder.audio_token``.

    These are the same keys and locations ``melt-eval``'s
    ``prompt.load_format_spec`` reads. There are no defaults: a checkpoint
    must be prompted in the format it was trained in, and guessing is how a
    wrong-but-fluent prompt ships (training#58).

    Raises:
        FileNotFoundError: If ``path`` does not exist; names ``format_config``.
        ValueError: If the file is not a mapping, a required key is missing,
            or a key has the wrong type; names the offending key.
    """
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(
            f"format_config not found: {config_path} (set format_config in the "
            "model profile to the checkpoint's training_config.yaml or "
            "eval_format.yaml; there is no default format)"
        )
    try:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"format_config {config_path} is not valid YAML: {exc}") from exc
    if config is None:
        config = {}
    if not isinstance(config, dict):
        raise ValueError(f"format_config {config_path} must be a YAML mapping")  # noqa: TRY004

    data = config.get("data") or {}
    model_cfg = config.get("model")
    decoder = (model_cfg.get("decoder") if isinstance(model_cfg, dict) else None) or {}
    if not isinstance(data, dict) or not isinstance(decoder, dict):
        # Config-file contents are ValueErrors uniformly (see module docstring path).
        raise ValueError(f"format_config {config_path}: data and model.decoder must be mappings")  # noqa: TRY004

    if "apply_chat_template" not in data:
        raise ValueError(
            f"format_config {config_path} has no data.apply_chat_template; "
            "refusing to guess the training format"
        )
    apply_chat_template = data["apply_chat_template"]
    if not isinstance(apply_chat_template, bool):
        raise ValueError(  # noqa: TRY004
            f"format_config {config_path}: data.apply_chat_template must be true or false, "
            f"got {apply_chat_template!r}"
        )

    audio_token = decoder.get("audio_token")
    if not isinstance(audio_token, str) or not audio_token:
        raise ValueError(
            f"format_config {config_path} has no model.decoder.audio_token; "
            "refusing to guess the audio token"
        )

    return FormatSpec(
        apply_chat_template=apply_chat_template,
        audio_token=audio_token,
        source=str(config_path),
    )


def _turn_content(turn: Turn, audio_token: str) -> str:
    """Return one turn's content: text, then one audio token per clip."""
    text = turn.text.strip()
    parts = text
    if text and turn.audio:
        parts += " "
    if turn.audio:
        parts += " ".join([audio_token] * len(turn.audio))
    return parts


def render_prompt(turns: list[Turn], spec: FormatSpec, tokenizer: object) -> tuple[str, list[np.ndarray]]:
    """Render ``turns`` to a prompt string plus every clip, in prompt order.

    With a chat template, every turn becomes a message (text stripped, then
    one ``audio_token`` per clip after it) and the tokenizer's
    ``apply_chat_template`` wraps them with a generation prompt. Without one,
    only the last user turn is expressible: it is rendered as raw text and
    only its clips are returned (history is dropped; ``notice()`` says so).

    Args:
        turns: Conversation turns (system/user/assistant), in order.
        spec: The checkpoint's format spec.
        tokenizer: Tokenizer providing ``apply_chat_template`` (duck-typed).

    Returns:
        ``(prompt, clips)`` with clips in the order their tokens appear.
    """
    if not spec.apply_chat_template:
        chosen: Turn | None = None
        for turn in reversed(turns):
            if turn.role == "user":
                chosen = turn
                break
        if chosen is None:
            chosen = turns[-1] if turns else Turn("user")
        return _turn_content(chosen, spec.audio_token), list(chosen.audio)

    messages = [{"role": turn.role, "content": _turn_content(turn, spec.audio_token)} for turn in turns]
    clips: list[np.ndarray] = []
    for turn in turns:
        clips.extend(turn.audio)
    prompt = tokenizer.apply_chat_template(  # type: ignore[attr-defined]
        messages, tokenize=False, add_generation_prompt=True
    )
    return prompt, clips


def check_length(n_prompt_tokens: int, max_new_tokens: int, limit: int) -> None:
    """Raise ``BackendInputError`` if prompt + new tokens exceed ``limit``.

    Raises:
        BackendInputError: When ``n_prompt_tokens + max_new_tokens > limit``;
            the message hints to clear the conversation.
    """
    if n_prompt_tokens + max_new_tokens > limit:
        raise BackendInputError(
            f"prompt is {n_prompt_tokens} tokens and up to {max_new_tokens} new tokens "
            f"would exceed this model's {limit}-token context: clear the conversation "
            "and try again with a shorter one"
        )


def merged_prompt_length(input_ids: Sequence[int], audio_token_id: int | None, n_audio_frames: int) -> int:
    """Return the merged audio+text length a prompt occupies in the decoder.

    ``_merge_embeddings`` / ``_inject_tensor`` removes each single
    ``audio_token_id`` placeholder from the text sequence and inserts that
    clip's encoder-output frames (after the adapter) in its place, so the
    merged length is ``len(input_ids) - placeholders + n_audio_frames`` where
    ``n_audio_frames`` is the total frames over all clips for this sample.

    Args:
        input_ids: Real (unpadded) token ids for one sample.
        audio_token_id: The placeholder id, or ``None`` if unknown.
        n_audio_frames: Total encoder/adapter output frames for all clips.
    """
    placeholders = 0
    if audio_token_id is not None:
        placeholders = sum(1 for token_id in input_ids if token_id == audio_token_id)
    return len(input_ids) - placeholders + n_audio_frames


def audio_limits(processor: object) -> tuple[int, float]:
    """Return ``(sampling_rate, max_audio_seconds)`` from a processor.

    Both values come from ``processor.feature_extractor`` (``sampling_rate``
    and ``n_samples``), never hard-coded: ``max_audio_seconds`` is
    ``n_samples / sampling_rate``.

    Raises:
        ValueError: If the feature extractor lacks either field.
    """
    fe = getattr(processor, "feature_extractor", None)
    if fe is None:
        fe = processor
    sampling_rate = getattr(fe, "sampling_rate", None)
    n_samples = getattr(fe, "n_samples", None)
    if sampling_rate is None:
        nested = getattr(fe, "extractor", None)
        sampling_rate = getattr(nested, "sampling_rate", None)
        n_samples = getattr(nested, "n_samples", None) if n_samples is None else n_samples
    if sampling_rate is None or n_samples is None:
        raise ValueError(
            "processor feature_extractor must define sampling_rate and n_samples "
            f"(got sampling_rate={sampling_rate!r}, n_samples={n_samples!r})"
        )
    rate = int(sampling_rate)
    return rate, int(n_samples) / rate


def _audio_output_frames(model: object, input_features: object, features_attention_mask: object) -> int:
    """Count adapter-output audio frames without running the encoder.

    Uses the model's own shape contract (``audio_stack._get_output_features_shape``,
    the same call ``_get_audio_embeddings`` uses to build the mask it then
    sums): encoder frame-rate change first, then the adapter's stacking.
    Falls back to the raw feature mask sum (a conservative over-estimate).
    """
    if input_features is None:
        return 0
    stack = getattr(model, "audio_stack", None)
    shape_fn = getattr(stack, "_get_output_features_shape", None) if stack is not None else None
    if callable(shape_fn):
        shape, mask = shape_fn(input_features, features_attention_mask)
        if mask is not None:
            return int(mask.sum().item())  # type: ignore[attr-defined]
        return int(shape[1])
    if features_attention_mask is not None:
        return int(features_attention_mask.sum().item())  # type: ignore[attr-defined]
    shape = getattr(input_features, "shape", None)
    return int(shape[1]) if shape is not None and len(shape) > 1 else 0


def _decoder_max_position_embeddings(model: object) -> int | None:
    """Return the decoder's ``max_position_embeddings``, or ``None`` if absent."""
    candidates: list[object] = []
    config = getattr(model, "config", None)
    candidates.append(getattr(config, "text_decoder_config", None))
    candidates.append(config)
    decoder = getattr(model, "text_decoder", None)
    candidates.append(getattr(decoder, "config", None))
    for candidate in candidates:
        limit = getattr(candidate, "max_position_embeddings", None) if candidate is not None else None
        if limit is not None:
            return int(limit)
    return None


def _audio_token_id(processor: object, model: object) -> int | None:
    """Return the placeholder token id from the processor or model config."""
    token_id = getattr(processor, "audio_token_id", None)
    if token_id is not None:
        return int(token_id)
    config = getattr(model, "config", None)
    token_id = getattr(config, "audio_token_id", None)
    return int(token_id) if token_id is not None else None


def _is_overflow_error(exc: BaseException) -> bool:
    """Return True if ``exc`` looks like a decoder context overflow.

    ``ValueError``/``RuntimeError`` count only when their message names a
    position/context/sequence-length limit. ``IndexError`` counts only when
    its message indicates such an overflow (the shared keywords above, or a
    PyTorch position-embedding lookup failure such as ``index out of range
    in self``); an unrelated ``IndexError`` (e.g. ``tuple index out of
    range``) propagates unchanged rather than being misreported as a
    too-long prompt.
    """
    if isinstance(exc, (ValueError, RuntimeError, IndexError)):
        message = str(exc).lower()
        if any(keyword in message for keyword in _OVERFLOW_KEYWORDS):
            return True
        if isinstance(exc, IndexError):
            return any(keyword in message for keyword in _INDEX_OVERFLOW_KEYWORDS)
    return False


def _reraise_generation_error(exc: BaseException) -> None:
    """Re-raise a generation failure, converting overflows to a clear hint."""
    if _is_overflow_error(exc):
        raise BackendInputError(_OVERFLOW_HINT) from exc
    raise exc


class MELTBackend(Backend):
    """Backend for MELT checkpoints (e.g. Fondue), loaded via ``from_pretrained``.

    Profile keys: ``checkpoint`` (required), ``processor`` (default: the
    checkpoint dir), ``format_config`` (required, no default), ``device``
    (default ``cuda`` if available else ``cpu``), ``dtype`` (default
    ``bfloat16``), ``attn_implementation`` (default ``flash_attention_2``),
    and optional ``presets`` (a list of ``{"label": ..., "text": ...}``).
    """

    name = "melt"
    sampling_rate: int
    max_audio_seconds: float | None

    def __init__(self, profile: dict) -> None:
        """Load the checkpoint, processor, and format spec named by ``profile``."""
        super().__init__(profile)
        checkpoint = profile.get("checkpoint")
        if not checkpoint:
            raise ValueError("melt profile requires 'checkpoint' (path to the checkpoint dir)")
        self.checkpoint = str(checkpoint)
        self.processor_path = str(profile.get("processor") or self.checkpoint)

        format_config = profile.get("format_config")
        if not format_config:
            raise ValueError(
                "melt profile requires 'format_config' (the checkpoint's "
                "training_config.yaml or eval_format.yaml); there is no default format"
            )
        self.format_spec = read_format(format_config)

        self.dtype = str(profile.get("dtype") or "bfloat16")
        self.attn_implementation = str(profile.get("attn_implementation") or "flash_attention_2")

        import torch
        from melt.modeling import MELTForCausalLM, MELTProcessor

        device = profile.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = str(device)
        torch_dtype = getattr(torch, self.dtype)

        self.model: object = MELTForCausalLM.from_pretrained(
            self.checkpoint,
            dtype=torch_dtype,
            attn_implementation=self.attn_implementation,
        )
        self.model = self.model.to(self.device).eval()  # type: ignore[attr-defined]
        self.processor: object = MELTProcessor.from_pretrained(self.processor_path)

        self.sampling_rate, max_seconds = audio_limits(self.processor)
        self.max_audio_seconds = max_seconds
        self._max_position_embeddings = _decoder_max_position_embeddings(self.model)

    def presets(self) -> list[Preset]:
        """Return canned transcribe/translate prompts (or the profile's presets)."""
        profile_presets = (getattr(self, "profile", {}) or {}).get("presets")
        if profile_presets:
            presets: list[Preset] = []
            for item in profile_presets:
                if isinstance(item, dict):
                    text = str(item.get("text", ""))
                    label = str(item.get("label") or text)
                    if text:
                        presets.append(Preset(label, text))
                elif isinstance(item, str) and item:
                    presets.append(Preset(item, item))
            return presets

        presets = []
        for label, lang in (
            ("en", "English"),
            ("it", "Italian"),
            ("de", "German"),
            ("fr", "French"),
            ("es", "Spanish"),
        ):
            presets.append(Preset(f"Transcribe ({label})", f"Transcribe the following {lang} audio:"))
        for label, lang in (("en", "English"), ("it", "Italian"), ("de", "German")):
            presets.append(
                Preset(f"Translate → {label}", f"Translate the following audio into {lang}:")
            )
        return presets

    def notice(self) -> str:
        """Return the one-line notice shown under the header (always non-empty)."""
        checkpoint = str(getattr(self, "checkpoint", "") or (getattr(self, "profile", {}) or {}).get("checkpoint", ""))
        if "fondue" in checkpoint.lower():
            notice = (
                "Fondue was trained on single-turn ASR/ST only: free chat and "
                "follow-up turns are out of distribution."
            )
        else:
            notice = "Trained-task prompts are in Examples."
        spec = getattr(self, "format_spec", None)
        if spec is not None and not spec.apply_chat_template:
            notice += " (history is not sent to this checkpoint.)"
        return notice

    def describe(self) -> str:
        """Return ``melt · <checkpoint name> · <device> · <dtype>``."""
        checkpoint = str(
            getattr(self, "checkpoint", "") or (getattr(self, "profile", {}) or {}).get("checkpoint", "")
        )
        device = str(getattr(self, "device", "") or (getattr(self, "profile", {}) or {}).get("device", ""))
        dtype = str(getattr(self, "dtype", "") or (getattr(self, "profile", {}) or {}).get("dtype", "bfloat16"))
        return f"melt · {Path(checkpoint).name} · {device} · {dtype}"

    def _multi_clip_model_inputs(self, moved: dict[str, object], clips: list[np.ndarray]) -> dict[str, object]:
        """Encode each clip separately and merge all clips for the text decoder.

        The model's single-call audio path only supports one audio token per
        sample: the processor concatenates clips and the model derives a
        single total frame count. For multi-turn conversations with audio in
        several turns, each clip is encoded on its own here (keeping the
        per-clip frame counts) and ``_merge_embeddings`` injects the clips at
        their placeholders in order. Returns ``model.generate`` inputs carrying
        merged ``inputs_embeds`` instead of raw ``input_features``.
        """
        import torch

        input_ids = moved.get("input_ids")
        if input_ids is None:
            raise BackendInputError("processor returned no input_ids for a multi-clip prompt")
        attention_mask = moved.get("attention_mask")
        hidden_parts: list[object] = []
        mask_parts: list[object] = []
        length_parts: list[object] = []
        for clip in clips:
            try:
                single = self.processor(  # type: ignore[operator]
                    text=[self.format_spec.audio_token],
                    audio=[[clip]],
                    sampling_rate=self.sampling_rate,
                    return_tensors="pt",
                )
            except ValueError as exc:
                raise BackendInputError(f"could not process the audio/text input: {exc}") from exc
            features = single["input_features"].to(self.device)
            if hasattr(self.model, "dtype"):
                features = features.to(self.model.dtype)  # type: ignore[attr-defined]
            features_mask = single.get("features_attention_mask")
            if features_mask is not None:
                features_mask = features_mask.to(self.device)
            hidden, out_mask, lengths, _aux = self.model._get_audio_embeddings(  # type: ignore[attr-defined]
                input_features=features,
                features_attention_mask=features_mask,
                output_attentions=False,
                output_hidden_states=False,
                return_dict=True,
            )
            hidden_parts.append(hidden)
            mask_parts.append(out_mask)
            length_parts.append(lengths)
        encoder_hidden = torch.cat(hidden_parts, dim=1)
        encoder_mask = torch.cat(mask_parts, dim=1)
        audio_lengths = torch.cat(length_parts, dim=1)
        text_embeds = self.model._get_text_embeddings(input_ids)  # type: ignore[attr-defined]
        inputs_embeds, merged_mask, _labels = self.model._merge_embeddings(  # type: ignore[attr-defined]
            decoder_input_embs=text_embeds,
            encoder_hidden_states=encoder_hidden,
            encoder_outputs_mask=encoder_mask,
            audio_lengths=audio_lengths,
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=None,
        )
        return {
            "input_ids": input_ids,
            "inputs_embeds": inputs_embeds,
            "attention_mask": merged_mask,
        }

    def generate(self, turns: list[Turn], params: GenerationParams) -> Iterator[str]:
        """Yield cumulative reply text for ``turns`` under ``params``.

        Streams token-by-token (cumulative) when ``num_beams == 1``; with
        ``num_beams > 1`` there is no streamer and the single decoded reply
        is yielded once. Multiple clips across turns are encoded separately
        and merged in prompt order. Raises ``BackendInputError`` before
        generation when the merged audio+text prompt plus ``max_new_tokens``
        would exceed the decoder's context, and for over-long clips.
        """
        import torch
        from transformers import TextIteratorStreamer

        max_seconds = self.max_audio_seconds
        if max_seconds is not None:
            for turn in turns:
                for clip in turn.audio:
                    duration = len(clip) / self.sampling_rate
                    if duration > max_seconds:
                        raise BackendInputError(
                            f"clip is {duration:g} s; this model takes at most "
                            f"{max_seconds:g} s per clip"
                        )

        prompt, clips = render_prompt(turns, self.format_spec, self.processor.tokenizer)  # type: ignore[attr-defined]
        try:
            inputs = self.processor(  # type: ignore[operator]
                text=[prompt],
                audio=[clips] if clips else None,
                sampling_rate=self.sampling_rate,
                return_tensors="pt",
            )
        except ValueError as exc:
            raise BackendInputError(f"could not process the audio/text input: {exc}") from exc

        moved: dict[str, object] = {
            key: value.to(self.device) for key, value in inputs.items() if hasattr(value, "to")
        }
        if moved.get("input_features") is not None:
            moved["input_features"] = moved["input_features"].to(self.model.dtype)  # type: ignore[attr-defined]

        # Pre-generation context check on the *merged* sequence: each audio
        # placeholder is replaced by that clip's adapter-output frames.
        input_ids = moved.get("input_ids")
        if input_ids is not None:
            ids_row = input_ids[0].tolist()  # type: ignore[attr-defined]
            attention = moved.get("attention_mask")
            if attention is not None:
                keep = attention[0].tolist()  # type: ignore[attr-defined]
                ids_row = [token for token, kept in zip(ids_row, keep) if kept]
            n_audio = (
                _audio_output_frames(self.model, moved.get("input_features"), moved.get("features_attention_mask"))
                if clips
                else 0
            )
            merged = merged_prompt_length(ids_row, _audio_token_id(self.processor, self.model), n_audio)
            limit = getattr(self, "_max_position_embeddings", None) or _decoder_max_position_embeddings(self.model)
            if limit is not None:
                check_length(merged, params.max_new_tokens, int(limit))

        if params.seed is not None:
            torch.manual_seed(params.seed)

        if len(clips) > 1:
            generate_kwargs = self._multi_clip_model_inputs(moved, clips)
        else:
            generate_kwargs = {
                "input_ids": moved.get("input_ids"),
                "input_features": moved.get("input_features"),
                "features_attention_mask": moved.get("features_attention_mask"),
                "attention_mask": moved.get("attention_mask"),
            }
        generate_kwargs.update(params.to_hf_kwargs())

        if params.num_beams > 1:
            try:
                with torch.no_grad():
                    generated = self.model.generate(**generate_kwargs)  # type: ignore[attr-defined]
            except BaseException as exc:  # noqa: BLE001 - converted/re-raised below
                _reraise_generation_error(exc)
            decode = getattr(self.processor, "batch_decode", None)
            if callable(decode):
                texts = decode(generated, skip_special_tokens=True)
                text = texts[0] if texts else ""
            else:
                text = self.processor.tokenizer.decode(generated[0], skip_special_tokens=True)  # type: ignore[attr-defined]
            yield text.strip()
            return

        streamer = TextIteratorStreamer(
            self.processor.tokenizer,  # type: ignore[attr-defined]
            skip_prompt=True,
            skip_special_tokens=True,
            timeout=0.25,
        )
        errors: list[BaseException] = []

        def _run() -> None:
            """Run generation in a thread, capturing any failure for the caller."""
            # Seed here too: torch's CPU RNG is per-thread state, so the
            # main-thread manual_seed above does not govern this worker.
            if params.seed is not None:
                torch.manual_seed(params.seed)
            try:
                with torch.no_grad():
                    self.model.generate(streamer=streamer, **generate_kwargs)  # type: ignore[attr-defined]
            except BaseException as exc:  # noqa: BLE001 - re-raised in the main thread
                errors.append(exc)

        thread = threading.Thread(target=_run, daemon=True)
        thread.start()
        accumulated = ""
        while True:
            try:
                piece = next(streamer)
            except StopIteration:
                break
            except QueueEmpty:
                if not thread.is_alive():
                    break
                continue
            accumulated += piece
            yield accumulated
        thread.join()
        if errors:
            _reraise_generation_error(errors[0])
