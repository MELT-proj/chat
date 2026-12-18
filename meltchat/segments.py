"""Sample eligible cuts from a local Shar tree and decode them to WAV files.

The stats and ASR parquet trees are indexed by the same row order as the
recordings inside a Shar leaf: row ``i`` of both parquet files belongs to the
cut at index ``i`` within that leaf's Shar tree. Only tiny row groups are read
at a time, so a large corpus is never loaded into memory.
"""

import math
import os
import random
import uuid
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

from meltchat.audio import load_audio
from meltchat.backends.base import BackendInputError
from meltchat.shar import SharError, SharLeaf

DEFAULT_SHAR_ROOT = Path("/mnt/scratch-nyx/giuseppe/melt/melt-data/shar")
DEFAULT_SHAR_STATS_ROOT = Path("/mnt/scratch-nyx/giuseppe/melt/melt-data/shar-stats")
DEFAULT_SHAR_ASR_ROOT = Path("/mnt/scratch-nyx/giuseppe/melt/melt-data/shar-asr-wer")

_STATS_COLUMNS = ("cut_id", "dataset", "language", "split", "duration_sec", "text")
_ASR_COLUMNS = ("cut_id", "asr_status", "asr_model", "asr_wer", "asr_cer")
_ANY_DATASET = "Any dataset"
_MAX_ATTEMPTS = 100


class SegmentError(Exception):
    """User-facing error when a usable segment cannot be selected or decoded."""


@dataclass(frozen=True)
class Segment:
    """Metadata for one selected cut from the stats and ASR parquet trees."""

    dataset: str
    language: str
    split: str
    cut_id: str
    duration_sec: float
    reference: str
    asr_model: str
    wer: float | None
    cer: float | None
    leaf: str
    row_index: int


@dataclass(frozen=True)
class LoadedSegment:
    """A selected segment together with the WAV written for it."""

    segment: Segment
    wav_path: Path


@dataclass(frozen=True)
class _Leaf:
    """A cheaply validated leaf: parquet paths, its Shar directory and row count."""

    name: str
    dataset: str
    stats_path: Path
    asr_path: Path
    shar_path: Path
    row_count: int


def _resolve_root(explicit: str | Path | None, env_name: str, default: Path) -> Path:
    """Resolve a data root: explicit argument, then env var, then default."""
    if explicit is not None and str(explicit):
        return Path(explicit)
    value = os.environ.get(env_name)
    if value:
        return Path(value)
    return default


def _optional_float(value: object) -> float | None:
    """Return ``value`` as a float, mapping ``None``, NaN and non-numbers to ``None``."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number


def _text(value: object) -> str:
    """Return a string field, or an empty string when it is absent."""
    return value if isinstance(value, str) else ""


def _count_rows(path: Path) -> int:
    """Return a parquet file's row count from its footer, or 0 if unreadable."""
    try:
        with pq.ParquetFile(path) as parquet:
            return parquet.metadata.num_rows
    except (OSError, pa.ArrowException, ValueError):
        return 0


def _read_row(path: Path, row_index: int, columns: tuple[str, ...]) -> dict:
    """Read one row, touching only the row group that contains it."""
    try:
        with pq.ParquetFile(path) as parquet:
            start = 0
            for group in range(parquet.metadata.num_row_groups):
                count = parquet.metadata.row_group(group).num_rows
                if row_index < start + count:
                    table = parquet.read_row_group(group, columns=list(columns))
                    return table.slice(row_index - start, 1).to_pylist()[0]
                start += count
    except (OSError, pa.ArrowException, ValueError, IndexError, KeyError) as exc:
        raise SegmentError(f"could not read row {row_index} from {path}: {exc}") from exc
    raise SegmentError(f"row index {row_index} is beyond {path} ({start} rows)")


def _index_ok(index: Path) -> bool:
    """Return whether an ``.idx`` sidecar has a cheaply checkable valid size.

    A usable index holds at least one entry offset plus the final sentinel, so
    at least two little-endian uint64 values (16 bytes) arranged in whole
    words. Only ``stat`` is used: the offsets themselves are never read here.
    """
    try:
        size = index.stat().st_size
    except OSError:
        return False
    return size >= 16 and size % 8 == 0


def _shard_tags(directory: Path, stem: str, suffix: str) -> set[str]:
    """Return tags of plain, indexed shards; compressed shards veto the stem.

    This mirrors the filename checks in :class:`SharLeaf` without opening any
    data or index file, so discovery stays cheap on a large Shar tree.
    """
    if any(directory.glob(f"{stem}.*.{suffix}.gz")):
        return set()
    tags: set[str] = set()
    for path in directory.glob(f"{stem}.*.{suffix}"):
        parts = path.name.split(".")
        if (
            len(parts) == 3
            and parts[0] == stem
            and parts[2] == suffix
            and parts[1].isdigit()
            and _index_ok(path.with_name(path.name + ".idx"))
        ):
            tags.add(parts[1])
    return tags


def _has_indexed_shards(directory: Path) -> bool:
    """Return whether ``directory`` passes the cheap checks for a plain Shar leaf."""
    try:
        if not directory.is_dir():
            return False
        cuts = _shard_tags(directory, "cuts", "jsonl")
        recordings = _shard_tags(directory, "recording", "tar")
    except OSError:
        return False
    return bool(cuts) and cuts == recordings


def _leaf_for(shar_root: Path, relative: Path, cuts_path: Path, asr_path: Path) -> _Leaf | None:
    """Return a cheaply validated leaf, or ``None`` if it is unusable or unreadable.

    ``SharLeaf`` is deliberately not constructed here: the full ``.idx`` offset
    arrays are only opened in :meth:`SegmentLibrary.load` for the chosen leaf.
    A bad footer or an unreadable leaf is skipped rather than breaking discovery.
    """
    shar_path = shar_root / relative
    try:
        if not _has_indexed_shards(shar_path):
            return None
        row_count = min(_count_rows(cuts_path), _count_rows(asr_path))
        if row_count <= 0:
            return None
    except (SharError, OSError, pa.ArrowException, ValueError):
        return None
    return _Leaf(
        name=relative.as_posix(),
        dataset=relative.parts[0],
        stats_path=cuts_path,
        asr_path=asr_path,
        shar_path=shar_path,
        row_count=row_count,
    )


def _build_leaves(shar_root: Path, stats_root: Path, asr_root: Path) -> dict[str, list[_Leaf]]:
    """Discover leaves that have aligned stats, ASR and a cheaply valid Shar leaf."""
    leaves: dict[str, list[_Leaf]] = {}
    if not stats_root.is_dir():
        return leaves
    try:
        cuts_paths = sorted(stats_root.glob("**/cuts.parquet"))
    except OSError:
        return leaves
    for cuts_path in cuts_paths:
        relative = cuts_path.parent.relative_to(stats_root)
        if relative == Path("."):
            continue
        asr_path = asr_root / relative / "asr_wer.parquet"
        if not asr_path.is_file():
            continue
        leaf = _leaf_for(shar_root, relative, cuts_path, asr_path)
        if leaf is not None:
            leaves.setdefault(leaf.dataset, []).append(leaf)
    return leaves


class SegmentLibrary:
    """Discover and sample eligible, scored cuts from a local Shar tree."""

    def __init__(
        self,
        shar_root: str | Path | None = None,
        stats_root: str | Path | None = None,
        asr_root: str | Path | None = None,
        *,
        rng: random.Random | None = None,
    ) -> None:
        """Store resolved data roots and an optional RNG; missing roots are allowed."""
        self.shar_root = _resolve_root(shar_root, "MELTCHAT_SHAR_ROOT", DEFAULT_SHAR_ROOT)
        self.stats_root = _resolve_root(stats_root, "MELTCHAT_SHAR_STATS_ROOT", DEFAULT_SHAR_STATS_ROOT)
        self.asr_root = _resolve_root(asr_root, "MELTCHAT_SHAR_ASR_ROOT", DEFAULT_SHAR_ASR_ROOT)
        self._rng = rng if rng is not None else random.Random()
        self._leaves: dict[str, list[_Leaf]] | None = None

    def _index(self) -> dict[str, list[_Leaf]]:
        """Build and cache the leaf index on first use."""
        if self._leaves is None:
            self._leaves = _build_leaves(self.shar_root, self.stats_root, self.asr_root)
        return self._leaves

    def datasets(self) -> list[str]:
        """Return sorted dataset names that have at least one usable leaf."""
        return sorted(self._index())

    def load(
        self,
        dataset: str | None,
        dest_dir: str | Path,
        *,
        sampling_rate: int,
        max_seconds: float | None,
    ) -> LoadedSegment:
        """Select an eligible cut and write its recording as a unique WAV in ``dest_dir``.

        Raises:
            SegmentError: If no eligible cut is found, the cut ids disagree, or
                the recording cannot be decoded or written. No WAV is left behind.
        """
        index = self._index()
        available = sorted(index)
        if dataset is None or dataset == "" or dataset == _ANY_DATASET:
            if not available:
                raise SegmentError("no datasets are available; check the Shar, stats and ASR roots")
            chosen = self._rng.choice(available)
        else:
            chosen = dataset
            if chosen not in index:
                raise SegmentError(f"unknown dataset {chosen!r}; available datasets: {available}")

        candidates = [leaf for leaf in index[chosen] if leaf.row_count > 0]
        if not candidates:
            raise SegmentError(f"dataset {chosen!r} has no usable leaves")

        dest = Path(dest_dir)
        dest.mkdir(parents=True, exist_ok=True)
        last_reason = "no eligible rows"
        readers: dict[str, SharLeaf] = {}

        for _ in range(_MAX_ATTEMPTS):
            leaf = self._rng.choice(candidates)
            row_index = self._rng.randrange(leaf.row_count)
            stats = _read_row(leaf.stats_path, row_index, _STATS_COLUMNS)
            asr = _read_row(leaf.asr_path, row_index, _ASR_COLUMNS)

            if asr.get("asr_status") != "scored":
                last_reason = f"row {row_index} in {leaf.name} is not scored"
                continue
            wer = _optional_float(asr.get("asr_wer"))
            cer = _optional_float(asr.get("asr_cer"))
            if wer is None and cer is None:
                last_reason = f"row {row_index} in {leaf.name} has no WER or CER"
                continue
            reference = stats.get("text")
            if not isinstance(reference, str) or not reference.strip():
                last_reason = f"row {row_index} in {leaf.name} has an empty reference"
                continue
            duration = _optional_float(stats.get("duration_sec"))
            if duration is None or not math.isfinite(duration):
                last_reason = f"row {row_index} in {leaf.name} has an invalid duration"
                continue
            if max_seconds is not None and duration > max_seconds:
                last_reason = f"row {row_index} in {leaf.name} is {duration:g} s, over the {max_seconds:g} s limit"
                continue

            stats_cut = _text(stats.get("cut_id"))
            asr_cut = _text(asr.get("cut_id"))
            if stats_cut != asr_cut:
                raise SegmentError(
                    f"cut id mismatch in {leaf.name} row {row_index}: stats {stats_cut!r} != ASR {asr_cut!r}"
                )
            reader = readers.get(leaf.name)
            if reader is None:
                try:
                    reader = SharLeaf(leaf.shar_path)
                except (SharError, OSError) as exc:
                    raise SegmentError(f"could not open Shar leaf {leaf.name}: {exc}") from exc
                readers[leaf.name] = reader
            try:
                shar_cut = _text(reader.read_cut(row_index).get("id"))
            except SharError as exc:
                raise SegmentError(f"could not read cut at row {row_index} in {leaf.name}: {exc}") from exc
            if shar_cut != stats_cut:
                raise SegmentError(
                    f"cut id mismatch in {leaf.name} row {row_index}: parquet {stats_cut!r} != Shar {shar_cut!r}"
                )

            segment = Segment(
                dataset=_text(stats.get("dataset")),
                language=_text(stats.get("language")),
                split=_text(stats.get("split")),
                cut_id=stats_cut,
                duration_sec=duration,
                reference=reference,
                asr_model=_text(asr.get("asr_model")),
                wer=wer,
                cer=cer,
                leaf=leaf.name,
                row_index=row_index,
            )

            try:
                member_name, data = reader.read_recording(row_index)
            except SharError as exc:
                raise SegmentError(f"could not read recording for cut {stats_cut}: {exc}") from exc
            suffix = Path(member_name).suffix or ".bin"
            temp_path = dest / f".segment-{uuid.uuid4().hex}{suffix}"
            try:
                temp_path.write_bytes(data)
                try:
                    samples = load_audio(temp_path, sampling_rate, max_seconds)
                except BackendInputError as exc:
                    raise SegmentError(f"could not decode recording for cut {stats_cut}: {exc}") from exc
            except OSError as exc:
                raise SegmentError(f"could not stage recording for cut {stats_cut}: {exc}") from exc
            finally:
                temp_path.unlink(missing_ok=True)

            output = dest / f"segment-{uuid.uuid4()}.wav"
            while output.exists():
                output = dest / f"segment-{uuid.uuid4()}.wav"
            try:
                sf.write(output, samples, sampling_rate)
            except (OSError, RuntimeError, ValueError, TypeError) as exc:
                output.unlink(missing_ok=True)
                raise SegmentError(f"could not write WAV for cut {stats_cut}: {exc}") from exc
            return LoadedSegment(segment, output)

        raise SegmentError(
            f"no eligible segment found in dataset {chosen!r} after {_MAX_ATTEMPTS} attempts "
            f"(last reason: {last_reason})"
        )
