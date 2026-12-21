#!/usr/bin/env python3
"""Report Windows commit headroom from Glimmer memory logs.

Usage: python3 guard_report.py LOG [LOG ...]
Prints a JSON array to stdout, one object per argument, in order.
Only the Python standard library is used.
"""

import json
import re
import sys
from decimal import Decimal, InvalidOperation

GIB = 1073741824
RESERVE_BYTES = 6 * GIB
TOLERANCE_GIB = Decimal("0.000001")

# Plain or exponent decimal, no sign, no underscores, no inf/nan spellings.
DECIMAL_RE = re.compile(r"^(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
UINT_RE = re.compile(r"^\d+$")
SIGNED_INT_RE = re.compile(r"^[+-]?\d+$")


def _parse_decimal(token):
    """Return a finite nonnegative Decimal, or None if not a valid decimal."""
    if not DECIMAL_RE.match(token):
        return None
    try:
        value = Decimal(token)
    except InvalidOperation:
        return None
    if not value.is_finite() or value < 0:
        return None
    return value


def _invalid(path):
    return {"file": path, "status": "invalid"}


def process(path):
    try:
        with open(path, "rb") as handle:
            raw = handle.read()
    except OSError:
        return _invalid(path)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return _invalid(path)

    lines = []
    for line in text.splitlines():
        if line.strip() == "":
            continue
        lines.append(line.split())

    if not lines:
        return _invalid(path)

    exit_code = None
    sample_lines = lines
    last = lines[-1]
    if last and last[0] == "exit":
        # Exit line must be exactly: exit CODE min available GiB VALUE
        if len(last) != 6 or last[2] != "min" or last[3] != "available" or last[4] != "GiB":
            return _invalid(path)
        if not SIGNED_INT_RE.match(last[1]):
            return _invalid(path)
        exit_value = _parse_decimal(last[5])
        if exit_value is None:
            return _invalid(path)
        try:
            exit_code = int(last[1], 10)
        except ValueError:
            return _invalid(path)
        sample_lines = lines[:-1]
        if not sample_lines:
            return _invalid(path)
    # Any other line starting with "exit" in sample position is rejected
    # below because it will not parse as a two-field sample.

    samples = []
    for fields in sample_lines:
        if len(fields) != 2:
            return _invalid(path)
        if _parse_decimal(fields[0]) is None:
            return _invalid(path)
        if not UINT_RE.match(fields[1]):
            return _invalid(path)
        try:
            samples.append(int(fields[1], 10))
        except ValueError:
            return _invalid(path)

    if not samples:
        return _invalid(path)

    if exit_code is not None:
        # Verify the declared minimum against the samples.
        try:
            min_gib_decimal = Decimal(min(samples)) / Decimal(GIB)
        except InvalidOperation:
            return _invalid(path)
        if abs(exit_value - min_gib_decimal) > TOLERANCE_GIB:
            return _invalid(path)

    first = samples[0]
    minimum = min(samples)
    # Commit = limit - headroom (constant limit assumed). The largest
    # increase since the first sample is first_headroom - smallest_headroom,
    # which is >= 0 because the first sample itself gives a delta of 0.
    peak_delta_bytes = first - minimum

    if exit_code is None:
        status = "partial"
    elif exit_code == 0:
        status = "ok"
    else:
        status = "failed"

    return {
        "file": path,
        "status": status,
        "samples": len(samples),
        "start_gib": round(first / GIB, 3),
        "min_gib": round(minimum / GIB, 3),
        "peak_delta_gib": round(peak_delta_bytes / GIB, 3),
        "below_reserve": any(value < RESERVE_BYTES for value in samples),
        "exit_code": exit_code,
    }


def main(argv):
    if not argv:
        print(json.dumps([]))
        return 2
    results = [process(path) for path in argv]
    print(json.dumps(results))
    return 1 if any(item.get("status") == "invalid" for item in results) else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
