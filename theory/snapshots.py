"""Read immutable prediction and study snapshots."""

import csv
import hashlib
import io
from pathlib import Path


PREDICTIONS = Path(__file__).with_name('predictions.csv')
STUDY_AT_CAPTURE = Path(__file__).with_name('study_at_freeze.csv')
PREDICTIONS_SHA256 = '46906aafc74a91c2d5555d862c3c3266217df70f982a360e69fd9a1822fc6d04'
STUDY_SHA256 = 'a36f85c4226c777bb78fdb783a50b833d4e47edf16313badac221a47b5eb4098'


def read_rows(path, expected_sha256=None):
    before = path.stat()
    raw = path.read_bytes()
    after = path.stat()
    if (before.st_mtime_ns, before.st_size) != (after.st_mtime_ns, after.st_size):
        raise ValueError(f'{path} changed while being read; use a completed copy')
    if expected_sha256 and hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError(f'{path} does not match its recorded SHA-256')
    if not raw.endswith(b'\n'):
        raise ValueError(f'{path} lacks a complete final CSV line; use a completed copy')
    reader = csv.DictReader(io.StringIO(raw.decode('utf-8-sig'), newline=''), strict=True)
    rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError(f'{path} contains an incomplete or malformed CSV row')
    return rows
