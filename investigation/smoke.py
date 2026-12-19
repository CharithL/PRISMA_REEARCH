"""Opt-in live smoke test of local Studio, including model calls and export."""

import argparse
import io
import json
import time
import zipfile

import requests

from .benchmark import audit


def smoke(question, rounds, width):
    url = "http://127.0.0.1:8765"
    response = requests.post(
        url + "/jobs",
        data={"question": question, "rounds": rounds, "width": width},
        headers={"X-Studio": "1"},
        timeout=20,
    )
    response.raise_for_status()
    token = response.json()["token"]
    previous = None
    while True:
        response = requests.get(url + "/jobs/" + token, timeout=20)
        response.raise_for_status()
        job = response.json()
        if job["message"] != previous:
            previous = job["message"]
            print(previous, flush=True)
        if "error" in job:
            raise RuntimeError(job["error"])
        if "run" in job:
            break
        time.sleep(1)
    path = url + "/runs/" + job["run"]
    response = requests.get(path, timeout=30)
    response.raise_for_status()
    data = response.json()
    archive = requests.get(path + "/export", timeout=30)
    archive.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(archive.content)) as z:
        state = json.loads(z.read("archive.json"))
        if state != data["state"] or z.read("report.txt").decode() != data["report"]:
            raise RuntimeError("Snapshot and download differ")
    result = audit(state)
    result["rounds"] = len(state["rounds"])
    result["errors"] = [e for r in state["rounds"] for e in r["errors"]]
    print(json.dumps(result, indent=2))
    if not result["claims"] or result["broken_links"] or result["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--width", type=int, default=1)
    args = parser.parse_args()
    smoke(args.question, args.rounds, args.width)
