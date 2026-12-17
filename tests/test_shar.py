"""Tests for the low-level indexed Shar reader."""

import json
import struct
import tarfile
from pathlib import Path

import pytest

from meltchat.shar import SharError, SharLeaf


def _offsets(values: list[int]) -> bytes:
    """Pack uint64 offsets (with sentinel) as little-endian bytes."""
    return struct.pack(f"<{len(values)}Q", *values)


def _write_leaf(directory: Path, ids_per_shard: list[list[str]]) -> tuple[list[str], list[bytes]]:
    """Write a synthetic Shar leaf with plain cuts JSONL, tar pairs and uint64 .idx sidecars."""
    directory.mkdir(parents=True, exist_ok=True)
    ids: list[str] = []
    payloads: list[bytes] = []
    for shard_no, shard_ids in enumerate(ids_per_shard):
        tag = f"{shard_no:06d}"
        cuts_path = directory / f"cuts.{tag}.jsonl"
        tar_path = directory / f"recording.{tag}.tar"
        cut_offsets: list[int] = []
        pairs: list[list[tuple[str, bytes]]] = []
        cut_bytes = bytearray()
        for cut_id in shard_ids:
            ids.append(cut_id)
            payload = f"audio for {cut_id}".encode()
            payloads.append(payload)
            cut = {"id": cut_id, "duration": 1.0}
            line = json.dumps(cut).encode("utf-8") + b"\n"
            cut_offsets.append(len(cut_bytes))
            cut_bytes.extend(line)
            metadata = json.dumps({"source": cut_id}).encode("utf-8")
            pairs.append([(f"{cut_id}.wav", payload), (f"{cut_id}.json", metadata)])
        cuts_path.write_bytes(cut_bytes)
        cuts_path.with_name(cuts_path.name + ".idx").write_bytes(_offsets(cut_offsets + [len(cut_bytes)]))
        with tar_path.open("wb") as f:
            pair_offsets: list[int] = []
            for pair in pairs:
                for name, payload in pair:
                    pair_offsets.append(f.tell())
                    info = tarfile.TarInfo(name)
                    info.size = len(payload)
                    f.write(info.tobuf(format=tarfile.USTAR_FORMAT))
                    f.write(payload)
                    f.write(b"\0" * ((-len(payload)) % 512))
            f.write(b"\0" * 1024)
            tar_size = f.tell()
        tar_path.with_name(tar_path.name + ".idx").write_bytes(_offsets(pair_offsets[::2] + [tar_size]))
    return ids, payloads


def test_reads_cuts_and_recordings_across_shards(tmp_path: Path) -> None:
    """Cuts and recordings are read by global index across two shards."""
    leaf = tmp_path / "leaf"
    ids, payloads = _write_leaf(leaf, [["cut-0", "cut-1"], ["cut-2"]])
    reader = SharLeaf(leaf)
    assert len(reader) == 3
    assert reader.read_cut(0)["id"] == ids[0]
    assert reader.read_cut(2)["id"] == ids[2]
    assert reader.read_recording(1) == (f"{ids[1]}.wav", payloads[1])


def test_missing_index_raises_shar_error(tmp_path: Path) -> None:
    """A data shard without its .idx sidecar is refused at construction time."""
    leaf = tmp_path / "leaf"
    _write_leaf(leaf, [["cut-0"], ["cut-1"]])
    (leaf / "cuts.000001.jsonl.idx").unlink()
    with pytest.raises(SharError, match="index"):
        SharLeaf(leaf)


def test_out_of_range_raises_shar_error(tmp_path: Path) -> None:
    """Negative and past-the-end indices raise SharError for both readers."""
    leaf = tmp_path / "leaf"
    _write_leaf(leaf, [["cut-0", "cut-1"]])
    reader = SharLeaf(leaf)
    for read in (reader.read_cut, reader.read_recording):
        with pytest.raises(SharError):
            read(-1)
        with pytest.raises(SharError):
            read(len(reader))


def test_unindexed_or_empty_leaf_raises_shar_error(tmp_path: Path) -> None:
    """An empty directory and a gz-only directory are both refused."""
    with pytest.raises(SharError):
        SharLeaf(tmp_path / "empty")
    gz_leaf = tmp_path / "gz-only"
    gz_leaf.mkdir()
    (gz_leaf / "cuts.000000.jsonl.gz").write_bytes(b"not readable\n")
    with pytest.raises(SharError):
        SharLeaf(gz_leaf)


def test_mismatched_shard_counts_raise_shar_error(tmp_path: Path) -> None:
    """Two cuts shards with only one recording tar are refused."""
    leaf = tmp_path / "leaf"
    _write_leaf(leaf, [["cut-0"], ["cut-1"]])
    (leaf / "recording.000001.tar").unlink()
    (leaf / "recording.000001.tar.idx").unlink()
    with pytest.raises(SharError):
        SharLeaf(leaf)
