import json
import subprocess

from .reader import ReaderError


def physics(request, *, binary='research'):
    process = subprocess.run(
        [str(binary), 'physics', '-', '--json-errors'],
        input=json.dumps(request, allow_nan=False),
        capture_output=True, encoding='utf-8', check=False,
    )
    if process.returncode:
        raise ReaderError(process.stderr.strip() or 'physics analysis failed')
    report = json.loads(process.stdout)
    if not isinstance(report, dict) or report.get('format') != 'scamper.physics/1':
        raise ReaderError('unsupported physics report')
    return report
