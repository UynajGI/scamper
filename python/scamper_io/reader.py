"""Read Carlo archives without a Rust runtime. Readers return plain dicts and lists.

read_archive(directory) returns manifest segments or one committed statistics
snapshot. read_legacy(file) and read_analysis(file) preserve the original field
names and absent metadata.
Optional conversions take a validated segment and one retained observable name.
FNV (segments) and SHA-256 (statistics) detect accidental corruption.
Only open HDF5 from trusted producers.
"""
import importlib
import io
import json
import math
from pathlib import Path
import re
from contextlib import contextmanager
from datetime import datetime

__all__ = [
    "ReaderError",
    "iter_archive",
    "read_archive",
    "observable_statistics",
    "read_legacy",
    "read_analysis",
    "to_numpy",
    "to_pandas",
    "to_xarray",
]

_MAX = (1 << 64) - 1
_SUFFIX = ".manifest.json"
_SNAPSHOT_FILES = {
    "archive.lock",
    "blocks.bin",
    "trajectory.bin",
    "PREVIOUS",
    "CURRENT.tmp",
    "PREVIOUS.tmp",
}
_STREAM = ("task_id", "chain", "replica", "base_seed")
_SHARED = ("stream", "range", "thermalization_end", "retention", "parameters",
           "versions", "observables")
_LEGACY = ("observables", "array_observables", "complex_observables")
_CURRENT = ("estimates", "array_estimates", "complex_estimates")
_COUNTS = ("base_seed", "thermalization_sweeps", "measurement_sweeps")


class ReaderError(ValueError):
    """Unreadable input, unsupported schema or inconsistent data."""


@contextmanager
def _at(location):
    try:
        yield
    except (ValueError, OSError, KeyError, TypeError, OverflowError, RuntimeError,
            IndexError, AttributeError) as exc:
        raise ReaderError(f"{location}: {exc}") from exc


def _require(ok, field):
    if not ok:
        raise ReaderError(f"invalid {field}")


def _obj(value, name):
    _require(isinstance(value, dict), name)
    return value


def _list(value, name):
    _require(isinstance(value, list), name)
    return value


def _text(value, name):
    _require(isinstance(value, str) and value.strip(), name)
    return value


def _uint(value, name, minimum=0, maximum=_MAX):
    _require(type(value) is int and minimum <= value <= maximum, name)
    return value


def _number(value, name, nonnegative=False):
    _require(type(value) in (float, int) and math.isfinite(value)
             and (not nonnegative or value >= 0), name)
    return value


def _numbers(values, name, length, nonnegative=False):
    _require(len(_list(values, name)) == length, name + ".shape")
    for value in values:
        _number(value, name, nonnegative)


def _pairs(items):
    result = {}
    for key, value in items:
        _require(key not in result, f"duplicate key {key}")
        result[key] = value
    return result


def _json(raw):
    value = json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs,
                       parse_float=lambda s: _number(float(s), s),
                       parse_constant=lambda s: _number(float(s), s))
    return _obj(value, "JSON root")


def _same(a, b):
    # Python equality alone would silently identify true, 1 and 1.0.
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def _metadata(meta, legacy):
    _obj(meta, "metadata")
    for key in (*_COUNTS, "n_tasks"):
        if not legacy or key in meta:
            _uint(meta[key], key)
    if not legacy or "version" in meta:
        _text(meta["version"], "version")
    if not legacy or "timestamp" in meta:
        stamp = _text(meta["timestamp"], "timestamp")
        # Jiff retains nanoseconds. Check the calendar without rounding the stored string.
        match = re.fullmatch(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.\d{1,9})?(Z|[+-]\d\d:\d\d)", stamp)
        _require(match, "timestamp")
        datetime.fromisoformat(match[1] + match[2].replace("Z", "+00:00"))
    return _obj(meta.get("attributes", {}), "attributes")


def _estimate(e):
    _number(e["mean"], "mean")
    _number(e["stderr"], "stderr", True)
    _number(e["autocorr_time"], "autocorr_time", True)
    _uint(e["n_bins"], "n_bins")


def _results(results, legacy=False):
    _obj(results, "results")
    if not legacy or "metadata" in results:
        _metadata(results["metadata"], legacy)
    names = _LEGACY if legacy else _CURRENT
    shapes = {}
    for key in names:
        for name, value in _obj(results.get(key, {}), key).items():
            with _at(f"{key}.{name}"):
                _text(name, "name")
                _require(name not in shapes, "duplicate observable")
                _obj(value, name)
                if key == names[0]:
                    _estimate(value)
                    shapes[name] = ()
                elif key == names[1]:
                    shape = _list(value["shape"], "shape")
                    elements = _list(value["elements"], "elements")
                    _require(shape and math.prod(_uint(d, "shape", 1) for d in shape)
                             == len(elements), "shape")
                    for e in elements:
                        _estimate(e)
                    shapes[name] = tuple(shape)
                else:
                    _estimate(value["re"])
                    _estimate(value["im"])
                    shapes[name] = None  # complex scalar, two consecutive f64 values
    return shapes


def _covariance(cov, scalars):
    axes = _list(cov["axes"], "covariance.axes")
    n = len(axes)
    _require(n and all(isinstance(a, str) and a in scalars for a in axes)
             and len(set(axes)) == n, "covariance.axes")
    values = cov["values"]
    _numbers(values, "covariance", n*n)
    for i, value in enumerate(values):
        r, c = divmod(i, n)
        _require(value == values[c*n+r] and (r != c or value >= 0), f"covariance[{r},{c}]")


def _coordinates(record):
    stream = tuple(_uint(record["stream"][k], k) for k in _STREAM)
    start = _uint(record["range"]["start"], "range.start")
    end = _uint(record["range"]["end"], "range.end", start+1)
    return stream, start, end


def _rows(retention, length):
    if retention == "Summary":
        return 0
    if retention == "Series":
        return length
    _require(_obj(retention, "retention").keys() == {"Bins"}, "retention")
    bins = retention["Bins"]
    width = _uint(bins["width"], "Bins.width", 1)
    counts = _list(bins["counts"], "Bins.counts")
    for count in counts:
        _require(_uint(count, "count", 1) == min(width, length), "Bins.counts")
        length -= count
    _require(length == 0, "Bins.counts coverage")
    return len(counts)


def _segment(s, manifest, tasks, streams):
    stream, start, end = _coordinates(s)
    if s["thermalization_end"] is not None:
        _uint(s["thermalization_end"], "thermalization_end", 0, start)
    _obj(s["parameters"], "parameters")
    versions = _obj(s["versions"], "versions")
    _require(versions and all(_text(v, "version") for v in versions.values()), "versions")
    shapes = _results(s["results"])
    obs = _obj(s["observables"], "observables")
    _require(shapes and shapes.keys() == obs.keys(), "observables")
    rows = _rows(s["retention"], end-start)
    samples = _obj(s["samples"], "samples")
    _require(samples.keys() == (shapes.keys() if rows else set()), "samples for retention")
    for name, shape in shapes.items():
        for field in ("unit", "normalization"):
            _text(obs[name][field], f"{name}.{field}")
        if rows:
            width = 2 if shape is None else math.prod(shape)
            _numbers(samples[name], f"samples.{name}", rows*width)
    if s["covariance"] is not None:
        _covariance(s["covariance"], s["results"]["estimates"])
    for key in _SHARED:
        _require(_same(s[key], manifest[key]), f"manifest disagreement on {key}")
    _require(_same(s["results"]["metadata"].get("attributes", {}), manifest["attributes"]),
             "manifest attributes")
    task = [s["parameters"], obs, stream[3], shapes]
    _require(_same(tasks.setdefault(stream[0], task), task),
             "conflicting task parameters, observables, seed, shape or type")
    thermal, prior, ranges = streams.setdefault(stream, (s["thermalization_end"], versions, []))
    _require(thermal == s["thermalization_end"] and prior == versions, "stream metadata")
    ranges.append((start, end))


def _checksum(raw):
    value = 0xcbf29ce484222325
    for byte in raw:
        value = ((value ^ byte) * 0x100000001b3) & _MAX
    return value


def read_archive(directory, *, tail="drop"):
    """Return verified segments in manifest order, preserving coordinate gaps.

    A StatisticsArchive has one cumulative segment per published CURRENT, not
    one per commit. Its range covers complete blocks and the committed partial
    block. For CURRENT, tail="drop" excludes partial rows from both mean
    and stderr; tail="reject" refuses incomplete blocks. The separate
    all_sample_mean includes every row. Generation zero has no commit. Online snapshots use retention
    'Summary' and samples={}, but still support observable_statistics().
    """
    return [segment for _, segment in iter_archive(directory, tail=tail)]


def observable_statistics(segment, name):
    """Return sample_count and mean for a named observable, even in summaries.

    Count measures original rows, not bins or array elements. Array means are
    flat in row-major order; complex means are {re, im}. Empty means are None.
    """
    results = segment["results"]
    count = segment["range"]["end"] - segment["range"]["start"]
    if name in results.get("estimates", {}):
        item = results["estimates"][name]
        mean = item.get("all_sample_mean", item["mean"])
    elif name in results.get("array_estimates", {}):
        elements = results["array_estimates"][name]["elements"]
        mean = [e.get("all_sample_mean", e["mean"]) for e in elements] if count else None
    elif name in results.get("complex_estimates", {}):
        pair = results["complex_estimates"][name]
        mean = {part: pair[part]["mean"] for part in ("re", "im")}
    else:
        raise ReaderError(f"unknown observable {name!r}")
    return {"sample_count": count, "mean": mean}


def _selected(manifest, points, chains, start, end, names):
    stream = manifest["stream"]
    span = manifest["range"]
    return (
        (points is None or stream["task_id"] in points)
        and (chains is None or stream["chain"] in chains)
        and (start is None or span["end"] > start)
        and (end is None or span["start"] < end)
        and (names is None or not set(names).isdisjoint(manifest["observables"]))
    )


def _payload(root, manifest, tasks, streams):
    directory = _text(manifest["directory"], "directory")
    _require(re.fullmatch(r"data-[A-Za-z0-9-]+", directory), "directory")
    fmt = manifest["format"]
    _require(fmt in ("Json", "Hdf5"), "format")
    data = root / directory / ("segment.json" if fmt == "Json" else "segment.h5")
    with _at(f"{data} {manifest['stream']}"):
        _require(
            not data.parent.is_symlink() and not data.is_symlink() and data.is_file(),
            "segment path",
        )
        raw = data.read_bytes()
        _require(
            _checksum(raw) == _uint(manifest["checksum_fnv1a64"], "checksum"),
            "checksum mismatch",
        )
        segment = _json(raw) if fmt == "Json" else _hdf5(raw, False)
        _segment(segment, manifest, tasks, streams)
        return segment


def _iter_manifests(root, manifests, filters):
    tasks, streams = {}, {}
    for index in range(len(manifests)):
        path = root / f"{index}{_SUFFIX}"
        _require(path.name in manifests and not path.is_symlink(), f"manifest index {index}")
        with _at(path.name):
            m = _json(path.read_bytes())
            _uint(m["major"], "major", 1, 1)
            _uint(m["minor"], "minor", 0, 2**32 - 1)
            _uint(m["index"], "index", index, index)
            _coordinates(m)
            if _selected(m, *filters):
                yield m, _payload(root, m, tasks, streams)
    for stream, (_, _, ranges) in streams.items():
        ranges.sort()
        for previous, current in zip(ranges, ranges[1:]):
            _require(previous[1] <= current[0], f"overlapping ranges in stream {stream}")


def iter_archive(directory, *, points=None, chains=None, start=None, end=None, names=None, tail="drop"):
    """Yield (manifest, verified segment) for intersecting half-open ranges.

    Filters apply to manifest coordinates. Only selected manifest payloads are
    opened. A CURRENT snapshot is verified as a whole and has no stream IDs.
    Exhaust the iterator to finish cross-segment validation.
    """
    root = Path(directory)
    _require(tail in ("drop", "reject"), "tail must be drop or reject")
    filters = points, chains, start, end, names
    with _at(root):
        entries = {path.name for path in root.iterdir()}
        if "CURRENT" in entries:
            from ._statistics import read_snapshot

            snapshot = read_snapshot(root)
            if snapshot is not None and _selected(snapshot[0], *filters):
                if tail == "reject" and snapshot[0]["partial_len"]:
                    raise ReaderError(f"incomplete final block: {snapshot[0]['partial_len']} samples")
                yield snapshot
            return
        manifests = {name for name in entries if name.endswith(_SUFFIX)}
        if not manifests and not entries.isdisjoint(_SNAPSHOT_FILES):
            raise ReaderError("missing CURRENT checkpoint")
        yield from _iter_manifests(root, manifests, filters)


def _optional(name):
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise ImportError(f"this operation requires the optional package {name}") from exc


def _child(group, key, kind):
    h5py = _optional("h5py")
    _require(isinstance(group.get(key, getlink=True), h5py.HardLink), f"{key} link")
    child = group[key]
    _require(isinstance(child, getattr(h5py, kind)), key)
    return child


def _dataset(group, key, dtype, shape=None):
    ds = _child(group, key, "Dataset")
    _require(not ds.is_virtual and not ds.external, f"{key} external storage")
    _require(ds.dtype.str[1:] == dtype and not ds.dtype.metadata, f"{key}.dtype")
    _require(ds.shape is not None and (shape is None or ds.shape == shape), f"{key}.shape")
    return ds


def _bytes(group, key):
    ds = _dataset(group, key, "u1")
    _require(ds.ndim == 1, key + ".shape")
    return ds[()].tobytes()


def _h5_estimates(group, array):
    mean = _dataset(group, "mean", "f8")
    _require(bool(mean.shape) == array, group.name + ".shape")
    columns = {"mean": mean[()].ravel().tolist()}
    for key in ("stderr", "autocorr_time", "n_bins"):
        dtype = "i8" if key == "n_bins" else "f8"
        columns[key] = _dataset(group, key, dtype, mean.shape)[()].ravel().tolist()
    elements = [dict(zip(columns, row)) for row in zip(*columns.values())]
    return {"shape": list(mean.shape), "elements": elements} if array else elements[0]


def _h5_legacy(file):
    out = {}
    for key in _LEGACY:
        if key not in file:
            continue
        group = _child(file, key, "Group")
        out[key] = {}
        for name in group:
            with _at(name):
                obs = _child(group, name, "Group")
                if key == "complex_observables":
                    value = {k: _h5_estimates(_child(obs, k, "Group"), False) for k in ("re", "im")}
                else:
                    value = _h5_estimates(obs, key == "array_observables")
                out[key][name] = value
    if "metadata" in file:
        meta = _child(file, "metadata", "Group")
        out["metadata"] = {}
        for key in ("version", "timestamp"):
            if key in meta:
                out["metadata"][key] = _bytes(meta, key).decode("utf-8")
        for key in _COUNTS:
            if key in meta:
                out["metadata"][key] = int(_dataset(meta, key, "i8", ())[()]) & _MAX
    return out


def _hdf5(raw, legacy):
    h5py = _optional("h5py")
    with h5py.File(io.BytesIO(raw), "r") as file:
        if legacy:
            return _h5_legacy(file)
        s = _json(_bytes(file, "header"))
        keys = {"header"}
        samples = _obj(s["samples"], "samples")
        for i, name in enumerate(sorted(samples)):
            _require(samples[name] == [], f"header.samples.{name}")
            key = f"samples_{i}"
            keys.add(key)
            ds = _dataset(file, key, "f8")
            _require(ds.ndim == 1, key + ".shape")
            samples[name] = ds[()].tolist()
        cov = s["covariance"]
        if cov is not None:
            keys.add("covariance")
            _require(cov["values"] == [], "header.covariance")
            n = len(cov["axes"])
            cov["values"] = _dataset(file, "covariance", "f8", (n, n))[()].ravel().tolist()
        _require(set(file) == keys, "HDF5 datasets")
        return s


def read_legacy(path):
    """Read historical Results::to_json or save_hdf5 output, without defaults."""
    path = Path(path)
    with _at(path):
        raw = path.read_bytes()
        out = _hdf5(raw, True) if raw.startswith(b"\x89HDF\r\n\x1a\n") else _json(raw)
        _require("major" not in out and "observables" in out, "legacy observables")
        _results(out, True)
        return out


def _runs(a, width, tail):
    previous = None
    indices = set()
    total = dropped = 0
    for run in _list(a["runs"], "runs"):
        stream, start, end = _coordinates(run)
        if previous is not None:
            prior, stop = previous
            _require(stream[0] == prior[0] and stream[2:] == prior[2:], "mixed streams")
            _require(stream[1] > prior[1] or (stream == prior and start > stop),
                     "run order or gap")
        previous = stream, end
        ids = _list(run["segments"], "segments")
        _require(0 < len(ids) <= end-start, "run segment count")
        for index in ids:
            _uint(index, "segment index")
            _require(index not in indices, "duplicate segment index")
            indices.add(index)
        count = _uint(run["dropped"], "run.dropped")
        _require(count == (end-start) % width and (not count or tail == "Drop"), "run tail")
        dropped += count
        total += end-start
    _require(indices and max(indices) == len(indices)-1, "segment indices")
    _require(_uint(a["dropped"], "dropped") == dropped, "dropped")
    _require(_uint(a["used"], "used") == total-dropped == width*a["blocks"], "used")


def read_analysis(path):
    """Validate a C03 record independently. Never follow its source path."""
    with _at(path):
        a = _json(Path(path).read_bytes())
        _uint(a["version"], "analysis version", 1, 1)
        _text(a["source"], "source")
        cfg = _obj(a["config"], "config")
        for key in ("x", "y"):
            _text(cfg[key], key)
        width = _uint(cfg["width"], "width", 1, 1 << 53)
        _require(cfg["tail"] in ("Drop", "Reject"), "tail")
        _number(cfg["factor"], "factor")
        _number(cfg["min_signal"], "min_signal", True)
        method = cfg["method"]
        if method == "Jackknife":
            _uint(a["blocks"], "blocks", 3)
        else:
            _require(_obj(method, "method").keys() == {"Bootstrap"}, "method")
            _uint(method["Bootstrap"]["draws"], "draws", 2)
            _uint(method["Bootstrap"]["seed"], "seed")
            _uint(a["blocks"], "blocks", 2)
        _runs(a, width, cfg["tail"])
        issue = a["ratio_issue"]
        _require(issue in (None, "Weak", "Zero", "ReplicateZero"), "ratio_issue")
        axes = ["mean_x", "mean_y", "variance_x", "difference"]
        if issue is None:
            axes.append("ratio")
        n = len(axes)
        _numbers(a["values"], "values", n)
        _numbers(a["stderr"], "stderr", n, True)
        _require((a["values"][0] == 0) == (issue == "Zero"), "ratio_issue")
        cov = a["covariance"]
        _require(cov["axes"] == axes, "analysis covariance.axes")
        _covariance(cov, axes)
        for i, err in enumerate(a["stderr"]):
            _require(math.isclose(err, math.sqrt(cov["values"][i*(n+1)]), rel_tol=1e-14),
                     f"stderr[{i}]")
        return a


def to_numpy(segment, name):
    """Return sample-major float64 or complex128 data, preserving array rank."""
    np = _optional("numpy")
    if name not in segment["samples"]:
        raise ReaderError(f"no retained samples for {name!r} ({segment['retention']})")
    data = np.asarray(segment["samples"][name], dtype=np.float64)
    results = segment["results"]
    if name in results.get("complex_estimates", {}):
        return data.view(np.complex128)
    if name in results.get("array_estimates", {}):
        return data.reshape(-1, *results["array_estimates"][name]["shape"])
    return data


def _coordinates_for_samples(segment, rows):
    np = _optional("numpy")
    retention = segment["retention"]
    counts = (np.ones(rows, dtype=np.uint64) if retention == "Series" else
              np.asarray(retention["Bins"]["counts"], dtype=np.uint64))
    starts = np.cumsum(counts) - counts + np.uint64(segment["range"]["start"])
    return starts, counts


def _attrs(segment, name):
    return {**segment["observables"][name], "stream": segment["stream"],
            "parameters": segment["parameters"], "retention": segment["retention"]}


def to_pandas(segment, name):
    """DataFrame indexed by original sample/bin start, with array indices as columns."""
    pd = _optional("pandas")
    data = to_numpy(segment, name)
    starts, _ = _coordinates_for_samples(segment, len(data))
    columns = [name] if data.ndim == 1 else pd.MultiIndex.from_product(
        [range(d) for d in data.shape[1:]], names=[f"dim_{i}" for i in range(data.ndim-1)])
    frame = pd.DataFrame(data.reshape(len(data), -1), columns=columns,
                         index=pd.Index(starts, name="sample"))
    frame.attrs.update(_attrs(segment, name))
    return frame


def to_xarray(segment, name):
    """DataArray with original sample/bin starts and observation counts."""
    xr = _optional("xarray")
    data = to_numpy(segment, name)
    starts, counts = _coordinates_for_samples(segment, len(data))
    dims = ["sample"] + [f"dim_{i}" for i in range(data.ndim-1)]
    return xr.DataArray(data, name=name, dims=dims, attrs=_attrs(segment, name),
                        coords={"sample": starts, "count": ("sample", counts)})
