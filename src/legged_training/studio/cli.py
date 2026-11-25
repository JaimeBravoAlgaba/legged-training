"""Terminal API for Studio tasks without importing Isaac Sim or NiceGUI."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .environment import EnvironmentService
from .jobs import JobService


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="legged-studio-cli")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("environment", help="JSON installation diagnosis")
    sub.add_parser("jobs", help="JSON list of job statuses")
    check = sub.add_parser("job", help="JSON status of one job")
    check.add_argument("id")
    tail = sub.add_parser("tail", help="Print recent execution log")
    tail.add_argument("id")
    stop = sub.add_parser("stop", help="Gracefully stop a job")
    stop.add_argument("id")
    args = parser.parse_args(argv)
    if args.command == "environment":
        print(json.dumps(EnvironmentService().diagnostic(), indent=2))
    elif args.command == "jobs":
        service = JobService()
        print(json.dumps([service.status(row["id"]) for row in service.list_all()], indent=2))
    elif args.command == "job":
        print(json.dumps(JobService().status(args.id), indent=2))
    elif args.command == "tail":
        print(JobService().tail(args.id))
    elif args.command == "stop":
        JobService().stop(args.id)
        print(f"Requested shutdown of job {args.id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
