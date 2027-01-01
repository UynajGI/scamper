"""Read a Carlo StatisticsArchive v1 snapshot without recovery or file mutation."""

import json
import math
import os
import sys
from hashlib import sha256
from struct import Struct

from .reader import (
    _at,
    _json,
    _list,
    _number,
    _numbers,
    _obj,
    _require,
    _text,
    _uint,
)

_HEADER = Struct("<QQQ")  # index, generation, completed batches
_FRAME = Struct("<QQQQ32s32s")  # index, prefix, suffix, inserted, payload hash, chain
_ZERO = bytes(sha256().digest_size)
_FIELDS = {
    "version",
    "observables",
    "block_size",
    "generation",
    "batches",
    "blocks",
    "chain",
    "retain_blocks",
    "trajectory",
    "levels",
    "partial_len",
    "partial_mean",
    "partial",
    "state",
}


def _chain(value):
    _require(len(_list(value, "chain")) == len(_ZERO), "chain length")
    return bytes(_uint(byte, "chain byte", 0, 255) for byte in value)


def _unseal(raw):
    _require(len(raw) >= len(_ZERO), "truncated record")
    body = memoryview(raw)[:-len(_ZERO)]
    digest = raw[-len(_ZERO):]
    _require(sha256(body).digest() == digest, "SHA-256 checksum mismatch")
    return body, digest


def _file(path):
    _require(not path.is_symlink() and path.is_file(), f"missing or unsafe {path.name}")
    return path.open("rb")


def _layout(cp):
    columns = {}
    width = 0
    for obs in _list(cp["observables"], "observables"):
        name = _text(obs["name"], "observable name")
        _require(name not in columns, f"duplicate observable {name!r}")
        size = 1
        for dim in _list(obs["shape"], f"{name}.shape"):
            size = _uint(size * _uint(dim, "dimension", 1), "observable width")
        columns[name] = slice(width, width + size)
        width += size
    _require(width > 0, "empty schema")
    size = _HEADER.size + width * cp["block_size"] * 8 + len(_ZERO)
    _require(size <= sys.maxsize, "block size overflow")
    return columns, width


def _levels(cp, width):
    levels = _list(cp["levels"], "levels")
    _require(1 <= len(levels) <= 64, "levels")
    for i, level in enumerate(levels):
        with _at(f"level {i}"):
            _numbers(level["mean"], "mean", width)
            _numbers(level["m2"], "m2", width, nonnegative=True)
            pending = level.get("pending")
            if i + 1 < len(levels) and (cp["blocks"] >> i) & 1:
                _numbers(pending, "pending", width)
            else:
                _require(pending is None, "unexpected pending block")


def _checkpoint(path):
    with _file(path) as file:
        body, _ = _unseal(file.read())
    cp = _json(body.tobytes())
    _require(cp.keys() <= _FIELDS, "unknown checkpoint fields")
    _uint(cp["version"], "statistics version", 1, 1)
    for key in ("generation", "batches", "blocks"):
        _uint(cp[key], key)
    _require(type(cp["retain_blocks"]) is bool, "retain_blocks")
    size = _uint(cp["block_size"], "block_size", 1)
    tail = _uint(cp["partial_len"], "partial_len", 0, size - 1)
    count = _uint(cp["blocks"] * size + tail, "sample count")
    columns, width = _layout(cp)
    _levels(cp, width)
    _numbers(cp["partial_mean"], "partial_mean", width)
    _numbers(cp["partial"], "partial", tail * width if cp["retain_blocks"] else 0)
    if cp["generation"] == 0:
        _require(
            not count and not cp["batches"] and cp.get("state") is None,
            "uncommitted checkpoint",
        )
    else:
        # The caller's state is itself JSON, including a possible literal null.
        json.loads(
            _text(cp["state"], "state"),
            parse_float=lambda s: _number(float(s), s),
            parse_constant=lambda s: _number(float(s), s),
        )
    return cp, columns, width, count


def _block(file, size, index, previous, cp):
    raw = file.read(size)
    _require(len(raw) == size, "truncated committed block")
    body, digest = _unseal(raw)
    stored, generation, batches = _HEADER.unpack_from(body)
    _require(stored == index, "block index")
    _uint(generation, "block generation", previous[0], cp["generation"])
    _uint(batches, "block batches", previous[1], cp["batches"])
    return body[_HEADER.size:], digest, (generation, batches)


def _append_rows(samples, columns, rows):
    for row in rows:
        _require(all(map(math.isfinite, row)), "nonfinite sample")
        for name, span in columns.items():
            samples[name].extend(row[span])


def _samples(root, cp, columns, width):
    expected = _chain(cp["chain"])
    if not cp["retain_blocks"]:
        _require(expected == _ZERO, "unexpected online block chain")
        return {}

    samples = {name: [] for name in columns}
    row = Struct(f"<{width}d")
    size = _HEADER.size + cp["block_size"] * row.size + len(_ZERO)
    end = _uint(cp["blocks"] * size, "committed log length")
    chain = _ZERO
    previous = (1, 0)
    path = root / "blocks.bin"
    with _file(path) as file:
        _require(os.fstat(file.fileno()).st_size >= end, "truncated committed blocks.bin")
        # CURRENT alone determines the prefix. Even a valid next block is private.
        for index in range(cp["blocks"]):
            with _at(f"blocks.bin block {index}"):
                data, digest, previous = _block(file, size, index, previous, cp)
                chain = sha256(chain + digest).digest()
                _append_rows(samples, columns, row.iter_unpack(data))
    _require(chain == expected, "committed block chain mismatch")
    tail = cp["partial"]
    _append_rows(samples, columns, (tail[i:i + width] for i in range(0, len(tail), width)))
    return samples


def _payload_hash(file, length):
    digest = sha256()
    while length:
        chunk = file.read(min(length, 65536))
        _require(chunk, "truncated trajectory payload")
        digest.update(chunk)
        length -= len(chunk)
    return digest.digest()


def _trajectory_frame(file, cursor, index, previous, chain):
    _require(file.tell() + _FRAME.size <= cursor["end"], "trajectory frame boundary")
    header = file.read(_FRAME.size)
    _require(len(header) == _FRAME.size, "truncated trajectory header")
    stored, prefix, suffix, inserted, digest, sealed = _FRAME.unpack(header)
    _require(
        stored == index and sha256(chain + header[:64]).digest() == sealed,
        "trajectory index or chain",
    )
    kept = prefix + suffix
    _require(
        kept <= previous and (not kept or cursor["mode"] == "Delta"),
        "trajectory splice",
    )
    _require(file.tell() + inserted <= cursor["end"], "trajectory payload boundary")
    _require(_payload_hash(file, inserted) == digest, "trajectory checksum mismatch")
    return _uint(kept + inserted, "trajectory frame size", 1), sealed


def _trajectory(root, cp):
    # Early v1 writers had no trajectory cursor. Validate later logs without
    # reconstructing caller states: splice bounds need only the previous length.
    if "trajectory" not in cp:
        return
    cursor = _obj(cp["trajectory"], "trajectory")
    _require(cursor.keys() == {"mode", "len", "end", "chain"}, "trajectory cursor")
    _require(cursor["mode"] in ("Off", "Full", "Delta"), "trajectory mode")
    end = _uint(cursor["end"], "trajectory end")
    count = _uint(cursor["len"], "trajectory length", 0, end // _FRAME.size)
    expected = _chain(cursor["chain"])
    if not count:
        _require(not end and expected == _ZERO, "empty trajectory")
        return
    _require(cp["generation"] and cursor["mode"] != "Off", "unexpected trajectory")
    previous, chain = 0, _ZERO
    with _file(root / "trajectory.bin") as file:
        for index in range(count):
            with _at(f"trajectory.bin frame {index}"):
                previous, chain = _trajectory_frame(file, cursor, index, previous, chain)
        _require(
            file.tell() == end and chain == expected,
            "committed trajectory chain or length",
        )


def _estimate(cp, i, count):
    # Match StatisticsArchive::statistics_at(name, 0): partial rows affect the
    # all-sample mean but do not form an extra bin in the standard error.
    level = cp["levels"][0]
    blocks = cp["blocks"]
    mean = stderr = None
    if count:
        a, b = level["mean"][i], cp["partial_mean"][i]
        weight = cp["partial_len"] / count
        if not blocks:
            mean = b
        elif math.copysign(1, a) == math.copysign(1, b):
            mean = a + (b - a) * weight
        else:
            mean = a * (1 - weight) + b * weight
    if blocks >= 2:
        stderr = math.sqrt(level["m2"][i] / (blocks - 1) / blocks)
    excluded = cp["partial_len"]
    return {
        "mean": level["mean"][i] if blocks else None,
        "stderr": stderr,
        "n_bins": blocks,
        "autocorr_time": None,
        "sample_count": count - excluded,
        "excluded": excluded,
        "tail_sum": cp["partial_mean"][i] * excluded,
        "all_sample_mean": mean,
    }


def _results(cp, columns, count):
    scalars, arrays = {}, {}
    for obs in cp["observables"]:
        name = obs["name"]
        span = columns[name]
        if obs["shape"]:
            elements = [_estimate(cp, i, count) for i in range(span.start, span.stop)]
            arrays[name] = {"shape": obs["shape"], "elements": elements}
        else:
            scalars[name] = _estimate(cp, span.start, count)
    return {
        "metadata": {"sample_count": count, "attributes": {}},
        "estimates": scalars,
        "array_estimates": arrays,
        "complex_estimates": {},
    }


def read_snapshot(root):
    """Adapt the verified committed prefix to one manifest/segment pair."""
    with _at("CURRENT"):
        cp, columns, width, count = _checkpoint(root / "CURRENT")
    samples = _samples(root, cp, columns, width)
    _trajectory(root, cp)
    if not cp["generation"]:
        return None

    # The statistical schema does not identify a simulation stream or units.
    shared = {
        "stream": dict.fromkeys(("task_id", "chain", "replica", "base_seed")),
        "range": {"start": 0, "end": count},
        "thermalization_end": None,
        "retention": "Series" if cp["retain_blocks"] else "Summary",
        "parameters": {},
        "versions": {"StatisticsArchive": str(cp["version"])},
        "observables": {
            obs["name"]: {"shape": obs["shape"], "unit": None, "normalization": None}
            for obs in cp["observables"]
        },
        "sample_count": count,
        "retain_blocks": cp["retain_blocks"],
        "generation": cp["generation"],
        "batches": cp["batches"],
        "blocks": cp["blocks"],
        "block_size": cp["block_size"],
        "partial_len": cp["partial_len"],
    }
    manifest = dict(shared, index=0, format="StatisticsArchive", attributes={})
    segment = dict(
        shared, samples=samples, results=_results(cp, columns, count), covariance=None
    )
    return manifest, segment
