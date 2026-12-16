# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Optional, Sequence, Set

from agentica.supervision.store import TERMINAL_STATUSES, VALID_STATUSES, find_task, get_task, list_tasks

_DEFAULT_USER = "default"


def _parse_status_set(text: str) -> Set[str]:
    values = {part.strip().lower() for part in text.split(",") if part.strip()}
    bad = sorted(values - VALID_STATUSES)
    if bad:
        raise argparse.ArgumentTypeError(f"invalid status: {', '.join(bad)}")
    if not values:
        raise argparse.ArgumentTypeError("at least one status is required")
    return values


def _task_payload(task) -> dict:
    return {"task": task.to_dict()} if task is not None else {"error": "not found"}


def _print_payload(payload: dict, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
        return
    task = payload.get("task")
    if not task:
        print(payload.get("error") or "not found")
        return
    print(f"{task['id']} {task['status']} {task['name']}")


def _status(args) -> int:
    task = get_task(args.task_id, args.user) if args.user is not None else find_task(args.task_id)
    payload = _task_payload(task)
    _print_payload(payload, args.json)
    if task is None:
        return 2
    return 0 if task.status in args.exit_when else 1


def _done(args) -> int:
    task = get_task(args.task_id, args.user) if args.user is not None else find_task(args.task_id)
    if task is None:
        return 2
    return 0 if task.status in TERMINAL_STATUSES else 1


def _list(args) -> int:
    owner = args.user if args.user is not None else ((os.getenv("AGENTICA_USER_ID") or "").strip() or _DEFAULT_USER)
    payload = {"tasks": [t.to_dict() for t in list_tasks(user_id=owner, include_done=args.include_done, limit=args.limit)]}
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    else:
        for task in payload["tasks"]:
            print(f"{task['id']} {task['status']} {task['name']}")
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentica supervise",
        description="Inspect durable supervision state from shell scripts and agentica watch.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    status = sub.add_parser(
        "status",
        help="Print a task status; exit 0 only when it matches --exit-when.",
        epilog="For agentica watch --done: agentica supervise status sv_...",
    )
    status.add_argument("task_id")
    status.add_argument("--user", default=None, help="Supervision owner (defaults to AGENTICA_USER_ID or matching task owner)")
    status.add_argument("--json", action="store_true", help="Emit the task as JSON")
    status.add_argument(
        "--exit-when",
        type=_parse_status_set,
        default=TERMINAL_STATUSES,
        help="Comma-separated statuses that make the command exit 0 (default: completed,failed,stopped,killed)",
    )
    status.set_defaults(func=_status)

    done = sub.add_parser(
        "done",
        help="Quiet check for watch --done: 0 when terminal, 1 when still active.",
    )
    done.add_argument("task_id")
    done.add_argument("--user", default=None, help="Supervision owner (defaults to AGENTICA_USER_ID or matching task owner)")
    done.set_defaults(func=_done)

    list_cmd = sub.add_parser("list", help="List supervision tasks")
    list_cmd.add_argument("--user", default=None, help="Supervision owner (default: AGENTICA_USER_ID or default)")
    list_cmd.add_argument("--include-done", action="store_true", help="Include all terminal tasks")
    list_cmd.add_argument("--limit", type=int, default=50, help="Maximum rows (default: 50)")
    list_cmd.add_argument("--json", action="store_true", help="Emit JSON")
    list_cmd.set_defaults(func=_list)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code or 0)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
