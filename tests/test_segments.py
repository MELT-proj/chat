"""Tests for the local Shar segment library."""

import io
import json
import random
import struct
import tarfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf

import meltchat.segments as segments_module
import meltchat.shar as shar_module
from meltchat.audio import load_audio
from meltchat.segments import Segment, SegmentError, SegmentLibrary
from meltchat.shar import SharLeaf

STATS_COLUMNS = ["cut_id", "dataset", "language", "split", "duration_sec", "text"]
ASR_COLUMNS = ["cut_id", "asr_status", "asr_model", "asr_wer", "asr_cer"]


def _row(
    cut_id: str,
    *,
    dataset: str = "ds_a",
    language: str = "en",
    split: str = "train",
    duration_sec: float = 0.25,
    text: str = "hello world",
    asr_status: str = "scored",
    asr_model: str = "test-asr",
    wer: float | None = 0.1,
    cer: float | None = 0.05,
) -> dict:
    """Return one aligned stats+ASR row with the real parquet column names."""
    return {
        "cut_id": cut_id,
        "dataset": dataset,
        "language": language,
        "split": split,
        "duration_sec": duration_sec,
        "text": text,
        "asr_status": asr_status,
        "asr_model": asr_model,
        "asr_wer": wer,
        "asr_cer": cer,
    }


def _wav_bytes(seconds: float, rate: int = 16000) -> bytes:
    """Return a tiny real PCM16 WAV of a 440 Hz tone."""
    buffer = io.BytesIO()
    t = np.arange(int(seconds * rate), dtype=np.float64) / rate
    samples = (0.25 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    sf.write(buffer, samples, rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def _offsets(values: list[int]) -> bytes:
    """Pack uint64 offsets (with sentinel) as little-endian bytes."""
    return struct.pack(f"<{len(values)}Q", *values)


def _write_shar_leaf(directory: Path, ids: list[str], payloads: list[bytes]) -> None:
    """Write a plain indexed Shar leaf with (wav, json) recording member pairs."""
    directory.mkdir(parents=True, exist_ok=True)
    tag = "000000"
    cuts_path = directory / f"cuts.{tag}.jsonl"
    tar_path = directory / f"recording.{tag}.tar"
    cut_bytes = bytearray()
    cut_offsets: list[int] = []
    for cut_id in ids:
        line = json.dumps({"id": cut_id, "duration": 1.0}).encode() + b"\n"
        cut_offsets.append(len(cut_bytes))
        cut_bytes.extend(line)
    cuts_path.write_bytes(cut_bytes)
    cuts_path.with_name(cuts_path.name + ".idx").write_bytes(_offsets(cut_offsets + [len(cut_bytes)]))
    pair_offsets: list[int] = []
    with tar_path.open("wb") as f:
        for cut_id, payload in zip(ids, payloads):
            members = (
                (f"{cut_id}.wav", payload),
                (f"{cut_id}.json", json.dumps({"id": cut_id}).encode()),
            )
            for name, data in members:
                pair_offsets.append(f.tell())
                info = tarfile.TarInfo(name)
                info.size = len(data)
                f.write(info.tobuf(format=tarfile.USTAR_FORMAT))
                f.write(data)
                f.write(b"\0" * ((-len(data)) % 512))
        f.write(b"\0" * 1024)
        tar_size = f.tell()
    tar_path.with_name(tar_path.name + ".idx").write_bytes(_offsets(pair_offsets[::2] + [tar_size]))


def _write_parquet(path: Path, rows: list[dict], columns: list[str]) -> None:
    """Write a tiny parquet file with exactly the requested columns."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table({column: [row[column] for row in rows] for column in columns})
    pq.write_table(table, path)


def _roots(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create empty shar/stats/asr roots under ``tmp_path``."""
    roots = (tmp_path / "shar", tmp_path / "stats", tmp_path / "asr")
    for root in roots:
        root.mkdir(parents=True, exist_ok=True)
    return roots


def _add_leaf(
    tmp_path: Path,
    leaf: str,
    rows: list[dict],
    *,
    wavs: list[bytes] | None = None,
    shar_ids: list[str] | None = None,
    indexed: bool = True,
    with_asr: bool = True,
) -> None:
    """Add one leaf with aligned stats/asr parquets and a Shar leaf to the synthetic roots."""
    shar_root, stats_root, asr_root = _roots(tmp_path)
    if wavs is None:
        wavs = [_wav_bytes(row["duration_sec"]) for row in rows]
    if indexed:
        ids = shar_ids if shar_ids is not None else [row["cut_id"] for row in rows]
        _write_shar_leaf(shar_root / leaf, ids, wavs)
    else:
        gz_leaf = shar_root / leaf
        gz_leaf.mkdir(parents=True, exist_ok=True)
        (gz_leaf / "cuts.000000.jsonl.gz").write_bytes(b"not readable\n")
    _write_parquet(stats_root / leaf / "cuts.parquet", rows, STATS_COLUMNS)
    if with_asr:
        _write_parquet(asr_root / leaf / "asr_wer.parquet", rows, ASR_COLUMNS)


def _library(tmp_path: Path, **kwargs: object) -> SegmentLibrary:
    """Build a SegmentLibrary pointed at the synthetic roots with a fixed RNG."""
    shar_root, stats_root, asr_root = _roots(tmp_path)
    return SegmentLibrary(shar_root, stats_root, asr_root, rng=random.Random(0), **kwargs)


def test_datasets_lists_only_eligible_datasets(tmp_path: Path) -> None:
    """Only leaves with asr parquet and a valid indexed Shar leaf contribute datasets."""
    _add_leaf(tmp_path, "ds_b/train/leaf0", [_row("b-0", dataset="ds_b")])
    _add_leaf(tmp_path, "ds_a/train/leaf0", [_row("a-0", dataset="ds_a")])
    _add_leaf(tmp_path, "ds_gz/train/leaf0", [_row("g-0", dataset="ds_gz")], indexed=False)
    _add_leaf(tmp_path, "ds_noasr/train/leaf0", [_row("n-0", dataset="ds_noasr")], with_asr=False)
    assert _library(tmp_path).datasets() == ["ds_a", "ds_b"]


def test_datasets_is_lazy_and_load_uses_shar_leaf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """datasets() never constructs SharLeaf nor reads full indexes; load() does both."""
    _add_leaf(tmp_path, "ds_a/leaf0", [_row("a-0")])
    real_leaf = segments_module.SharLeaf
    real_read_shard = shar_module._read_shard

    def _forbidden(path: object) -> object:
        """Fail if discovery touches the expensive Shar reader."""
        raise AssertionError(f"full Shar index read during discovery: {path}")

    monkeypatch.setattr(segments_module, "SharLeaf", _forbidden)
    monkeypatch.setattr(shar_module, "_read_shard", _forbidden)
    library = _library(tmp_path)
    assert library.datasets() == ["ds_a"]

    opened: list[Path] = []

    def _tracking(path: str | Path) -> SharLeaf:
        """Record which Shar leaf load opens, then delegate to the real reader."""
        opened.append(Path(path))
        return real_leaf(path)

    monkeypatch.setattr(segments_module, "SharLeaf", _tracking)
    monkeypatch.setattr(shar_module, "_read_shard", real_read_shard)
    result = library.load("ds_a", tmp_path / "dest", sampling_rate=16000, max_seconds=None)
    assert result.segment.cut_id == "a-0"
    assert opened == [tmp_path / "shar" / "ds_a" / "leaf0"]


def test_datasets_skips_corrupt_and_unreadable_leaves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bad parquet footer, an unreadable footer or an empty .idx skips only its leaf."""
    _add_leaf(tmp_path, "ds_ok/leaf0", [_row("ok-0", dataset="ds_ok")])
    _add_leaf(tmp_path, "ds_corrupt/leaf0", [_row("c-0", dataset="ds_corrupt")])
    _add_leaf(tmp_path, "ds_unreadable/leaf0", [_row("u-0", dataset="ds_unreadable")])
    _add_leaf(tmp_path, "ds_bad_idx/leaf0", [_row("i-0", dataset="ds_bad_idx")])
    shar_root, stats_root, _asr_root = _roots(tmp_path)
    (stats_root / "ds_corrupt/leaf0/cuts.parquet").write_bytes(b"not a parquet file")
    for index in (shar_root / "ds_bad_idx/leaf0").glob("*.idx"):
        index.write_bytes(b"")
    unreadable = stats_root / "ds_unreadable/leaf0/cuts.parquet"
    real_count_rows = segments_module._count_rows

    def _count_rows(path: Path) -> int:
        """Simulate an unreadable footer for one leaf only."""
        if path == unreadable:
            raise OSError("simulated unreadable parquet")
        return real_count_rows(path)

    monkeypatch.setattr(segments_module, "_count_rows", _count_rows)
    library = _library(tmp_path)
    assert library.datasets() == ["ds_ok"]
    result = library.load("ds_ok", tmp_path / "dest", sampling_rate=16000, max_seconds=None)
    assert result.segment.cut_id == "ok-0"


def test_load_returns_metadata_wav_and_decoded_audio(tmp_path: Path) -> None:
    """The loaded segment carries exact metadata and a single decoded WAV in dest."""
    row = _row(
        "cut-xyz",
        dataset="ds_a",
        language="en",
        split="train",
        duration_sec=0.25,
        text="hello world",
        asr_model="test-asr",
        wer=0.125,
        cer=0.05,
    )
    _add_leaf(tmp_path, "ds_a/leaf0", [row])
    dest = tmp_path / "dest"
    result = _library(tmp_path).load("ds_a", dest, sampling_rate=16000, max_seconds=30.0)

    assert result.segment == Segment(
        dataset="ds_a",
        language="en",
        split="train",
        cut_id="cut-xyz",
        duration_sec=0.25,
        reference="hello world",
        asr_model="test-asr",
        wer=0.125,
        cer=0.05,
        leaf="ds_a/leaf0",
        row_index=0,
    )
    assert result.wav_path.parent == dest
    assert result.wav_path.exists()
    samples = load_audio(result.wav_path, 16000, None)
    assert samples.ndim == 1
    assert samples.dtype == np.float32
    assert abs(len(samples) - 0.25 * 16000) <= 160
    assert list(dest.iterdir()) == [result.wav_path]


def test_load_respects_dataset_choice_and_rejects_unknown(tmp_path: Path) -> None:
    """A named dataset is honoured; an unlisted dataset is refused."""
    _add_leaf(tmp_path, "ds_a/leaf0", [_row("a-0", dataset="ds_a")])
    _add_leaf(tmp_path, "ds_b/leaf0", [_row("b-0", dataset="ds_b")])
    library = _library(tmp_path)
    dest = tmp_path / "dest"
    assert library.load("ds_b", dest, sampling_rate=16000, max_seconds=None).segment.dataset == "ds_b"
    with pytest.raises(SegmentError, match="nope"):
        library.load("nope", dest, sampling_rate=16000, max_seconds=None)


def test_load_filters_unscored_overlong_and_empty_text(tmp_path: Path) -> None:
    """Ineligible rows are skipped; a library of only invalid rows raises."""
    invalid = [
        _row("unscored", asr_status="pending"),
        _row("overlong", duration_sec=31.0),
        _row("empty-text", text="   "),
        _row("no-metrics", wer=float("nan"), cer=float("nan")),
    ]
    valid = _row("valid", wer=0.2, cer=0.1)
    rows = invalid + [valid]
    wavs = [_wav_bytes(0.1)] * len(invalid) + [_wav_bytes(0.25)]
    _add_leaf(tmp_path, "ds_a/leaf0", rows, wavs=wavs)
    result = _library(tmp_path).load("ds_a", tmp_path / "dest", sampling_rate=16000, max_seconds=30.0)
    assert result.segment.cut_id == "valid"
    assert result.segment.wer == 0.2
    assert result.segment.cer == 0.1

    bad_root = tmp_path / "bad"
    _add_leaf(bad_root, "ds_a/leaf0", invalid, wavs=[_wav_bytes(0.1)] * len(invalid))
    with pytest.raises(SegmentError, match="eligible"):
        _library(bad_root).load("ds_a", bad_root / "dest", sampling_rate=16000, max_seconds=30.0)


def test_load_rejects_unreadable_recording_and_cleans_temp(tmp_path: Path) -> None:
    """An undecodable recording becomes SegmentError and leaves no files behind."""
    _add_leaf(tmp_path, "ds_a/leaf0", [_row("bad-audio")], wavs=[b"this is not audio"])
    dest = tmp_path / "dest"
    with pytest.raises(SegmentError, match="bad-audio"):
        _library(tmp_path).load("ds_a", dest, sampling_rate=16000, max_seconds=None)
    assert list(dest.iterdir()) == []


def test_cut_id_mismatch_raises_and_leaves_no_wav(tmp_path: Path) -> None:
    """A parquet/Shar cut-id disagreement names both ids and writes no WAV."""
    _add_leaf(
        tmp_path,
        "ds_a/leaf0",
        [_row("parquet-cut")],
        shar_ids=["shar-cut"],
        wavs=[_wav_bytes(0.25)],
    )
    dest = tmp_path / "dest"
    with pytest.raises(SegmentError) as excinfo:
        _library(tmp_path).load("ds_a", dest, sampling_rate=16000, max_seconds=None)
    assert "parquet-cut" in str(excinfo.value)
    assert "shar-cut" in str(excinfo.value)
    assert list(dest.iterdir()) == []


def test_missing_roots_empty_datasets_and_load_error(tmp_path: Path) -> None:
    """Missing roots are not an init error: discovery is empty and load fails visibly."""
    shar_root = tmp_path / "no-shar"
    stats_root = tmp_path / "no-stats"
    asr_root = tmp_path / "no-asr"
    library = SegmentLibrary(shar_root, stats_root, asr_root, rng=random.Random(0))
    assert library.datasets() == []
    with pytest.raises(SegmentError):
        library.load(None, tmp_path / "dest", sampling_rate=16000, max_seconds=None)


def test_env_var_overrides_roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With no explicit roots, the three env vars override the defaults."""
    _add_leaf(tmp_path, "ds_a/leaf0", [_row("a-0", dataset="ds_a")])
    monkeypatch.setenv("MELTCHAT_SHAR_ROOT", str(tmp_path / "shar"))
    monkeypatch.setenv("MELTCHAT_SHAR_STATS_ROOT", str(tmp_path / "stats"))
    monkeypatch.setenv("MELTCHAT_SHAR_ASR_ROOT", str(tmp_path / "asr"))
    assert SegmentLibrary(rng=random.Random(0)).datasets() == ["ds_a"]


def test_output_wav_unique_and_in_dest(tmp_path: Path) -> None:
    """Two loads produce two distinct WAV files inside dest."""
    _add_leaf(tmp_path, "ds_a/leaf0", [_row("a-0"), _row("a-1")])
    library = _library(tmp_path)
    dest = tmp_path / "dest"
    first = library.load("ds_a", dest, sampling_rate=16000, max_seconds=None)
    second = library.load("ds_a", dest, sampling_rate=16000, max_seconds=None)
    assert first.wav_path != second.wav_path
    assert first.wav_path.parent == dest
    assert second.wav_path.parent == dest
    assert first.wav_path.exists() and second.wav_path.exists()
    assert sorted(path.name for path in dest.iterdir()) == sorted([first.wav_path.name, second.wav_path.name])
