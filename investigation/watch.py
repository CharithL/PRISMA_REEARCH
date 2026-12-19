"""Periodic living review updates for a saved investigation."""

import argparse
import json
import time

from .director import Archive, run
from .intake import discover


def refresh(key, width=3, archive=None, **kwargs):
    db = archive or Archive()
    old = db.load(key)
    state = run(
        old["question"],
        rounds=1,
        width=width,
        archive=db,
        resume=key,
        refresh=True,
        extended=True,
        **kwargs,
    )
    return {
        "run": key,
        "status": state["status"],
        "sources_added": state["rounds"][-1]["new_sources"],
        "claims_added": sorted(set(state["claims"]) - set(old["claims"])),
        "claims_withdrawn": sorted(set(old["claims"]) - set(state["claims"])),
        "errors": state["rounds"][-1]["errors"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("key")
    parser.add_argument(
        "--hours", type=int, default=0, help="Repeat interval. Defaults to one update."
    )
    parser.add_argument("--width", type=int, default=3)
    args = parser.parse_args()
    if args.hours < 0:
        parser.error("Interval cannot be negative")
    while True:
        print(json.dumps(refresh(args.key, args.width, search=discover)), flush=True)
        if not args.hours:
            break
        time.sleep(args.hours * 3600)
