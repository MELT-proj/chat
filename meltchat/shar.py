"""Low-level reader for plain (uncompressed) Shar leaves.

A Shar leaf stores cuts in ``cuts.<shard>.jsonl`` and recordings in
``recording.<shard>.tar``. Each data file has a ``.idx`` sidecar holding
little-endian uint64 offsets into that file, with a final sentinel equal to
the file size. This module reads those offsets directly: no lhotse, no
melteval, no shared file handles.
"""

import json
import struct
import tarfile
from bisect import bisect_right
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

_HEADER_SIZE = 512


class SharError(Exception):
    """User-facing error for a missing, malformed or out-of-range Shar entry."""


@dataclass(frozen=True)
class _Shard:
    """One data file, its index sidecar, and the offsets into that data file."""

    data: Path
    index: Path
    offsets: tuple[int, ...]
    count: int


def _discover(directory: Path, stem: str, suffix: str) -> dict[int, Path]:
    """Find plain shard files keyed by numeric suffix, refusing compressed ones."""
    compressed = sorted(directory.glob(f"{stem}.*.{suffix}.gz"))
    if compressed:
        raise SharError(f"compressed shard is not supported: {compressed[0]} (expected plain .{suffix})")
    found: dict[int, Path] = {}
    for path in directory.glob(f"{stem}.*.{suffix}"):
        parts = path.name.split(".")
        if len(parts) == 3 and parts[0] == stem and parts[2] == suffix and parts[1].isdigit():
            found[int(parts[1])] = path
    return found


def _read_shard(data: Path) -> _Shard:
    """Load and validate the ``.idx`` sidecar belonging to one data file."""
    index = data.with_name(data.name + ".idx")
    if not index.is_file():
        raise SharError(f"missing index for {data}: expected {index}")
    raw = index.read_bytes()
    if not raw:
        raise SharError(f"empty index {index}")
    if len(raw) % 8:
        raise SharError(f"misaligned index {index}: {len(raw)} bytes is not a multiple of 8")
    if len(raw) < 16:
        raise SharError(f"index {index} has no entry offsets (only a sentinel)")
    offsets = struct.unpack(f"<{len(raw) // 8}Q", raw)
    if offsets[-1] <= offsets[0]:
        raise SharError(f"empty shard indexed by {index}")
    if any(later < earlier for earlier, later in pairwise(offsets)):
        raise SharError(f"non-monotonic offsets in index {index}")
    return _Shard(data=data, index=index, offsets=offsets, count=len(offsets) - 1)


class SharLeaf:
    """A directory of plain, indexed Shar shards, addressed by global cut index."""

    def __init__(self, path: str | Path) -> None:
        root = Path(path)
        if not root.is_dir():
            raise SharError(f"Shar leaf is not a directory: {root}")
        cuts = _discover(root, "cuts", "jsonl")
        recordings = _discover(root, "recording", "tar")
        if not cuts:
            raise SharError(f"no plain cuts shards found in {root}")
        if not recordings:
            raise SharError(f"no plain recording shards found in {root}")
        if set(cuts) != set(recordings):
            raise SharError(f"shard mismatch in {root}: cuts {sorted(cuts)} vs recordings {sorted(recordings)}")
        self._cuts: list[_Shard] = []
        self._recordings: list[_Shard] = []
        self._cumulative: list[int] = []
        total = 0
        for key in sorted(cuts):
            cut_shard = _read_shard(cuts[key])
            rec_shard = _read_shard(recordings[key])
            if cut_shard.count != rec_shard.count:
                raise SharError(
                    f"count mismatch in shard {key}: {cut_shard.count} cuts vs {rec_shard.count} recordings ({root})"
                )
            total += cut_shard.count
            self._cumulative.append(total)
            self._cuts.append(cut_shard)
            self._recordings.append(rec_shard)
        self._total = total

    def __len__(self) -> int:
        """Return the total number of cuts across all shards."""
        return self._total

    def _locate(self, index: int) -> tuple[int, int]:
        """Map a global cut index to ``(shard position, local cut index)``."""
        if index < 0 or index >= self._total:
            raise SharError(f"cut index {index} out of range [0, {self._total})")
        shard = bisect_right(self._cumulative, index)
        start = self._cumulative[shard - 1] if shard else 0
        return shard, index - start

    def read_cut(self, index: int) -> dict:
        """Return the parsed cut JSON at global cut ``index``."""
        shard_no, local = self._locate(index)
        shard = self._cuts[shard_no]
        start, end = shard.offsets[local], shard.offsets[local + 1]
        with shard.data.open("rb") as f:
            f.seek(start)
            raw = f.read(end - start)
        if len(raw) != end - start:
            raise SharError(f"truncated cut at index {index} in {shard.data}")
        try:
            cut = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SharError(f"invalid cut JSON at index {index} in {shard.data}: {exc}") from exc
        if not isinstance(cut, dict):
            raise SharError(f"cut at index {index} in {shard.data} is not a JSON object")
        return cut

    def read_recording(self, index: int) -> tuple[str, bytes]:
        """Return ``(member_name, data_bytes)`` for the recording at global index."""
        shard_no, local = self._locate(index)
        shard = self._recordings[shard_no]
        header_offset = shard.offsets[local]
        with shard.data.open("rb") as f:
            f.seek(header_offset)
            header = f.read(_HEADER_SIZE)
            if len(header) != _HEADER_SIZE:
                raise SharError(f"truncated tar header at index {index} in {shard.data}")
            try:
                info = tarfile.TarInfo.frombuf(header, "utf-8", "surrogateescape")
            except (tarfile.TarError, EOFError) as exc:
                raise SharError(f"invalid tar header at index {index} in {shard.data}: {exc}") from exc
            name = info.name
            if name.endswith((".nodata", ".nometa")):
                raise SharError(f"recording {name} at index {index} is a placeholder, not audio")
            payload = f.read(info.size)
            if len(payload) != info.size:
                raise SharError(f"truncated tar member {name} at index {index} in {shard.data}")
        return name, payload
