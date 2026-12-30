"""Read the same per-observable records as the Carlo archive adapter."""

import json
from pathlib import Path
import subprocess

from .reader import ReaderError


def read_records(path, *, binary='research'):
    """Read a committed archive directory or legacy results file via research.

    Returns one dict per segment and observable, in manifest/name order.
    sample_count is original coverage, retained_rows counts series rows or bins,
    and samples is flat (None for summaries). Unknown coverage stays None.
    This does not run a job or require its original input or accelerator.
    """
    result = subprocess.run(
        [str(binary), 'records', str(Path(path)), '--json-errors'],
        stdin=subprocess.DEVNULL, capture_output=True, encoding='utf-8', check=True,
    )
    rows = json.loads(result.stdout)
    if not isinstance(rows, list) or any(
        not isinstance(row, dict) or row.get('format') != 'scamper.record/1' for row in rows
    ):
        raise ReaderError('unsupported record format')
    return rows
