"""Argument-list interface to the research binary. Paths stay local to the caller."""

import json
from pathlib import Path
import subprocess


class Job:
    """One JSON input and Carlo output root. Failed calls preserve stderr and argv."""

    def __init__(self, binary, input_file, root):
        self.binary = str(binary)
        self.input_file = Path(input_file)
        self.root = Path(root)

    def _command(self, action):
        return [self.binary, action, str(self.input_file), str(self.root)]

    def _call(self, action):
        result = subprocess.run(self._command(action), check=True, capture_output=True,
                                encoding='utf-8', stdin=subprocess.DEVNULL)
        return json.loads(result.stdout)

    def validate(self):
        return self._call('validate')

    def start(self, *, resume=False, pause_after_commit=False):
        """Return a Popen. With pause enabled, send a newline after the first
        non-final commit to continue, or terminate at that durable boundary.
        """
        args = self._command('resume' if resume else 'run')
        if pause_after_commit:
            args.append('--pause-after-commit')
        return subprocess.Popen(args, encoding='utf-8', stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE,
                                stdin=subprocess.PIPE if pause_after_commit else subprocess.DEVNULL)

    def run(self):
        return self._call('run')

    def status(self):
        """Return the last verified boundary, independent of process liveness."""
        return self._call('status')

    def resume(self):
        return self._call('resume')

    def results(self):
        """Return committed archive directories in order for reader.read_archive."""
        return [Path(path) for path in self._call('results')['archives']]
