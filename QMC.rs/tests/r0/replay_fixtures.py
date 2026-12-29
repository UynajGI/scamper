"""Materialize the two archived replay_writer.rs runs for legacy_samples.

The archive contains concatenated, unmodified HDF5 files in manifest order.
The hashes pin these captures, including HDF5 timestamps, not future runs.
"""
import argparse
import hashlib
import lzma
from pathlib import Path


ARCHIVE = Path(__file__).with_name('replay-v1.xz')
FILES = (
    ('hdf5/old-CtiSiam.h5', 43832, '5d7c733acd7af1a6d1ed2ce31be5c099ea1a39e9f428555a975c2f088f33a90d'),
    ('hdf5/old-DqmcHubbard.h5', 52695, 'bcf2d9c6f3aa16b69f0760ba0e9d6c1ccfe59eecc41b17fdec2dcf0aae730d98'),
    ('hdf5/old-SteadyTwoLevel.h5', 35640, 'a95469ed03b3e73dc4c63fc1f7c0edb13db07d79751877c717555fa498f29783'),
    ('hdf5/old-WormHeisenberg.h5', 38497, '369d21fdeb18f559bbce5347fc70684faccd9411793109685279a574416478b7'),
    ('mpi/old-CtiSiam.h5', 43832, 'e2fcd31818e04673176acdb866dea0eb8b7927f91b2f4b9840b5148fd6caac4d'),
    ('mpi/old-DqmcHubbard.h5', 52695, 'c29a3c52f539739f2208585a2e93bff7d70d8600af8041b6d761453f21c594f3'),
    ('mpi/old-SteadyTwoLevel.h5', 35640, 'cc557be4afcae7b39d3eab6ed283e41952f38b7832a5cbb44add5cbaa50ffd1d'),
    ('mpi/old-WormHeisenberg.h5', 38497, 'c217bf2c73a3cfb2a2763114dcb306df3a3de20257b48d079c49945152d195b7'),
)


def verify(name, data, size, digest):
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f'invalid historical fixture {name}')
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='new output directory, or source with --pack')
    parser.add_argument('--pack', action='store_true', help='archive verified original captures')
    args = parser.parse_args()
    root = args.directory
    if args.pack:
        raw = b''.join(verify(name, (root / name).read_bytes(), size, digest)
                       for name, size, digest in FILES)
        with ARCHIVE.open('xb') as archive:
            archive.write(lzma.compress(raw))
        return

    with lzma.open(ARCHIVE) as archive:
        files = {name: verify(name, archive.read(size), size, digest)
                 for name, size, digest in FILES}
        if archive.read(1):
            raise ValueError('trailing fixture data')
    root.mkdir(mode=0o700)
    for group in ('hdf5', 'mpi'):
        (root / group).mkdir()
    for name, data in files.items():
        with (root / name).open('xb') as handle:
            handle.write(data)


if __name__ == '__main__':
    main()
