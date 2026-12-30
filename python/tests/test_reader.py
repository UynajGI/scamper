"""Integration tests against the files produced by research_fixture."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

from scamper_io import reader


def load(path):
    return json.loads(path.read_bytes())


def save(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def commit_copy(manifest, data_path):
    record = load(manifest)
    checksum = 0xCBF29CE484222325
    for byte in data_path.read_bytes():
        checksum = ((checksum ^ byte) * 1099511628211) % (1 << 64)
    record["checksum_fnv1a64"] = checksum
    save(manifest, record)


class ReaderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(os.environ["SCAMPER_FIXTURE_DIR"])

    def copy(self, name):
        temp = tempfile.TemporaryDirectory(dir=self.root)
        self.addCleanup(temp.cleanup)
        source = self.root / name
        dest = Path(temp.name) / name
        if source.is_dir():
            return shutil.copytree(source, dest)
        return shutil.copyfile(source, dest)

    def test_archive(self):
        root = self.root / "json"
        before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
        first, second = reader.read_archive(root)
        self.assertEqual(before, {p: p.read_bytes() for p in root.rglob("*") if p.is_file()})
        for i, segment in enumerate([first, second]):
            m = load(root / f"{i}.manifest.json")
            self.assertEqual(segment, load(root / m["directory"] / "segment.json"))
            self.assertEqual(segment["range"], {"start": 10 + 2*i, "end": 12 + 2*i})
        self.assertEqual(first["stream"], dict(task_id=17, chain=3, replica=2, base_seed=2**64-1))
        self.assertIs(type(first["stream"]["base_seed"]), int)
        self.assertIs(first["parameters"]["periodic"], True)
        self.assertEqual(first["parameters"]["lattice"], [2, 3])
        self.assertEqual(first["parameters"]["temperature"], 0.125)
        self.assertEqual(first["covariance"], dict(axes=["X", "Y"], values=[1., 2., 2., 4.]))
        results = first["results"]
        self.assertEqual(results["metadata"]["attributes"], {"rng": "SplitMix64"})
        x = results["estimates"]["X"]
        self.assertEqual(x, dict(mean=2., stderr=1., autocorr_time=1., n_bins=2))
        self.assertIs(type(x["mean"]), float)
        self.assertIs(type(x["n_bins"]), int)
        self.assertEqual(results["array_estimates"]["pair"]["shape"], [1, 2])
        self.assertEqual(results["complex_estimates"]["z"]["im"]["mean"], 4.)
        bins, summary = reader.read_archive(self.root / "retained")
        self.assertEqual(bins["retention"]["Bins"], dict(width=4, counts=[4, 1]))
        self.assertEqual(summary["retention"], "Summary")
        self.assertEqual(summary["samples"], {})

    def test_legacy(self):
        path = self.copy("legacy.json")
        old = load(path)
        self.assertEqual(reader.read_legacy(path), old)
        del old["metadata"]
        save(path, old)
        self.assertNotIn("metadata", reader.read_legacy(path))
        old["array_observables"]["pair"]["shape"] = [3]
        save(path, old)
        with self.assertRaisesRegex(reader.ReaderError, "shape"):
            reader.read_legacy(path)

    def test_analysis(self):
        a = reader.read_analysis(self.root / "analysis.json")
        self.assertEqual(a["runs"][0]["segments"], [0, 1])
        self.assertEqual((a["blocks"], a["used"], a["dropped"]), (4, 4, 0))
        for actual, expected in zip(a["values"], [2., 4., 4/3, 0., 2.]):
            self.assertAlmostEqual(actual, expected, places=14)
        self.assertIsNone(a["ratio_issue"])
        self.assertEqual(len(a["covariance"]["values"]), 25)
        weak = reader.read_analysis(self.root / "weak.json")
        self.assertEqual(weak["ratio_issue"], "Weak")
        self.assertNotIn("ratio", weak["covariance"]["axes"])
        self.assertEqual(weak["config"]["method"]["Bootstrap"], dict(draws=32, seed=9))
        for field, value in [("version", True), ("used", 3), ("ratio_issue", "Weak"),
                             ("stderr", [0.]*5), ("values", [1.])]:
            with self.subTest(field=field), self.assertRaises(reader.ReaderError):
                path = self.copy("analysis.json")
                save(path, {**a, field: value})
                reader.read_analysis(path)

    def test_manifest(self):
        for key, value in [("major", 2), ("directory", "data-../"), ("index", False),
                           ("checksum_fnv1a64", 0), ("attributes", {}), ("format", "CSV")]:
            root = self.copy("json")
            path = root / "0.manifest.json"
            save(path, {**load(path), key: value})
            with self.subTest(key=key), self.assertRaises(reader.ReaderError):
                reader.read_archive(root)
        path = self.copy("json") / "0.manifest.json"
        path.unlink()
        with self.assertRaisesRegex(reader.ReaderError, "index"):
            reader.read_archive(path.parent)
        root = self.copy("json")
        data = root / load(root / "0.manifest.json")["directory"] / "segment.json"
        data.write_bytes(data.read_bytes()[:30])
        with self.assertRaisesRegex(reader.ReaderError, "checksum"):
            reader.read_archive(root)

    def test_invalid_json(self):
        for prefix in (b'"major":1,', b'"extra":NaN,', b'"extra":1e999,'):
            root = self.copy("json")
            path = root / "0.manifest.json"
            path.write_bytes(path.read_bytes().replace(b'{', b'{' + prefix, 1))
            with self.subTest(prefix=prefix), self.assertRaises(reader.ReaderError):
                reader.read_archive(root)

    def test_segment_validation_after_checksum(self):
        for keys, value in [
            (("samples", "z"), [1., 2.]), (("samples", "X"), [True, 3.]),
            (("covariance", "axes"), ["X", "X"]), (("covariance", "values"), [1., 2., 0., 4.]),
            (("results", "array_estimates", "pair", "shape"), [2, 1]),
            (("results", "estimates", "X", "stderr"), -1.),
            (("results", "estimates", "X", "n_bins"), 2.0),
            (("range",), dict(start=11, end=13)), (("parameters", "periodic"), 1),
            (("retention",), {"Bins": dict(width=2, counts=[1, 1])}),
        ]:
            root = self.copy("json")
            manifest = root / "1.manifest.json"
            m = load(manifest)
            path = root / m["directory"] / "segment.json"
            segment = load(path)
            node = segment
            for k in keys[:-1]:
                node = node[k]
            node[keys[-1]] = value
            if keys[0] in m:
                m[keys[0]] = segment[keys[0]]
                save(manifest, m)
            save(path, segment)
            commit_copy(manifest, path)
            with self.subTest(keys=keys), self.assertRaises(reader.ReaderError):
                reader.read_archive(root)

    def test_gap_and_manifest_order(self):
        root = self.copy("json")
        manifest = root / "0.manifest.json"
        path = root / load(manifest)["directory"] / "segment.json"
        for p in (manifest, path):
            save(p, {**load(p), "range": dict(start=18, end=20)})
        commit_copy(manifest, path)
        self.assertEqual([s["range"]["start"] for s in reader.read_archive(root)], [18, 12])

    def test_hdf5(self):
        archive = self.root / "hdf5"
        if not archive.exists():
            self.skipTest("generate with the Rust hdf5 feature")
        if importlib.util.find_spec("h5py") is None:
            with self.assertRaisesRegex(ImportError, "h5py"):
                reader.read_archive(archive)
            return
        import h5py
        self.assertEqual(reader.read_archive(archive), reader.read_archive(self.root / "json"))
        old = reader.read_legacy(self.root / "legacy.h5")
        expected = reader.read_legacy(self.root / "legacy.json")
        for key in ("n_tasks", "attributes"):
            del expected["metadata"][key]
        # Jiff uses Z in JSON and may display UTC as +00:00 in HDF5.
        for record in (old, expected):
            meta = record["metadata"]
            meta["timestamp"] = meta["timestamp"].replace("+00:00", "Z")
        self.assertEqual(old, expected)
        for dtype, shape in [("f4", (2, 2)), ("f8", (4,))]:
            root = self.copy("hdf5")
            manifest = root / "0.manifest.json"
            path = root / load(manifest)["directory"] / "segment.h5"
            with h5py.File(path, "r+") as f:
                del f["covariance"]
                f.create_dataset("covariance", shape=shape, dtype=dtype)
            commit_copy(manifest, path)
            with self.assertRaisesRegex(reader.ReaderError, "covariance"):
                reader.read_archive(root)

    def test_conversions(self):
        first = reader.read_archive(self.root / "json")[0]
        bins = reader.read_archive(self.root / "retained")[0]
        for pkg, convert in [("numpy", reader.to_numpy), ("pandas", reader.to_pandas),
                             ("xarray", reader.to_xarray)]:
            with self.subTest(pkg=pkg):
                if importlib.util.find_spec(pkg) is None:
                    with self.assertRaisesRegex(ImportError, pkg):
                        convert(first, "z")
                    continue
                z = convert(first, "z")
                pair = convert(bins, "pair")
                if pkg == "pandas":
                    self.assertEqual(pair.index.tolist(), [16, 20])
                    self.assertEqual(pair.loc[20, (0, 1)], 6.)
                    self.assertEqual(z.iloc[1, 0], 3+6j)
                else:
                    self.assertEqual(pair.shape, (2, 1, 2))
                    self.assertEqual(z.dtype.name, "complex128")
                    self.assertEqual(z[1].item(), 3+6j)
                    if pkg == "xarray":
                        self.assertEqual(pair.coords["sample"].values.tolist(), [16, 20])
                        self.assertEqual(pair.coords["count"].values.tolist(), [4, 1])
