"""Replay a reviewed, local standard-library Python experiment on Linux."""

import argparse
import hashlib
import json
import math
import subprocess
import tempfile
from pathlib import Path


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay(script, data, expected, tolerance=1e-6):
    if (
        not expected
        or not all(
            isinstance(k, str) and type(v) in (float, int) and math.isfinite(v)
            for k, v in expected.items()
        )
        or not math.isfinite(tolerance)
        or tolerance < 0
    ):
        raise ValueError("Expected finite named measurements and nonnegative tolerance")
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        inputs = {}
        for source, name in ((script, "study.py"), (data, "data.csv")):
            if not source.is_file() or source.stat().st_size > 64_000_000:
                raise ValueError("Invalid input file")
            copy = tmp / name
            copy.write_bytes(source.read_bytes())
            inputs[name] = fingerprint(copy)
        limits = [
            "/usr/bin/prlimit",
            "--as=536870912",
            "--cpu=20",
            "--fsize=1048576",
            "--nofile=64",
            "--nproc=32",
            "--",
        ]
        cmd = [
            "bwrap",
            "--unshare-all",
            "--die-with-parent",
            "--new-session",
            "--clearenv",
            "--cap-drop",
            "ALL",
            "--ro-bind",
            "/usr",
            "/usr",
            "--symlink",
            "usr/lib",
            "/lib",
            "--symlink",
            "usr/lib64",
            "/lib64",
            "--tmpfs",
            "/tmp",
            "--dev",
            "/dev",
            "--ro-bind",
            str(tmp),
            "/input",
            "--chdir",
            "/input",
            *limits,
            "/usr/bin/python3",
            "-I",
            "-S",
            "/input/study.py",
        ]
        with tempfile.TemporaryFile() as out:
            subprocess.run(
                cmd,
                check=True,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.DEVNULL,
                timeout=30,
            )
            out.seek(0)
            result = json.load(out)
    if (
        not isinstance(result, dict)
        or set(expected) != set(result)
        or not all(
            type(v) in (int, float) and math.isfinite(v) for v in result.values()
        )
    ):
        raise ValueError("Experiment output did not match measurement schema")
    return {
        "inputs": inputs,
        "reported": expected,
        "observed": result,
        "tolerance": tolerance,
        "within_tolerance": all(
            abs(v - result[k]) <= tolerance for k, v in expected.items()
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("script", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("expected", type=json.loads)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    args = parser.parse_args()
    output = replay(args.script, args.data, args.expected, args.tolerance)
    print(json.dumps(output, indent=2))
    if not output["within_tolerance"]:
        raise SystemExit(1)
