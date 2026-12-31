#!/usr/bin/env python3
"""Wait until Ring 1 has been continuously idle for at least N seconds.

Reads the StarGate worker status only.  Does not drain, restart, or send any
requests.  Exits 0 when the idle condition holds; exits 3 on timeout/error.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
import time

WORKERS = "/Users/jordiposthumus/DSG/workers.sh"


def read_ring(ring: str) -> dict:
    out = subprocess.check_output([WORKERS, "status"], text=True, timeout=30)
    data = json.loads(out)
    for worker in data.get("workers", []):
        if worker.get("id") == ring:
            return worker
    raise SystemExit(f"ring {ring!r} not present in workers status")


def parse_iso(value: str | None) -> dt.datetime | None:
    if not value:
        return None
    try:
        parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (ValueError, TypeError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed


def _is_zero(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value == 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ring", default="ds41f-ring")
    ap.add_argument("--idle-seconds", type=int, default=600)
    ap.add_argument("--poll", type=float, default=15.0)
    ap.add_argument("--max-wait", type=int, default=7200)
    ap.add_argument("--notice-every", type=int, default=60)
    ap.add_argument("--once", action="store_true", help="check once and exit 0/3")
    args = ap.parse_args()

    started = time.monotonic()
    last_notice = 0.0
    while True:
        try:
            w = read_ring(args.ring)
        except Exception as exc:  # noqa: BLE001 - status probe is best effort
            print(f"[{dt.datetime.now(dt.timezone.utc).isoformat()}] status error: {exc}", flush=True)
            if args.once:
                return 3
            if time.monotonic() - started > args.max_wait:
                return 3
            time.sleep(args.poll)
            continue

        now = dt.datetime.now(dt.timezone.utc)
        last = parse_iso(w.get("last_request_finished_at"))
        idle = (now - last).total_seconds() if last else None
        load = w.get("load")
        exec_cap = w.get("execution_capacity") or {}
        waiting = exec_cap.get("waiting")
        queued = w.get("queued")
        declined = w.get("declined")
        active = w.get("active_seconds")
        healthy = w.get("is_healthy") is True

        idle_ok = idle is not None and idle >= args.idle_seconds
        quiet_ok = _is_zero(load) and _is_zero(waiting) and _is_zero(queued)
        if idle_ok and quiet_ok and healthy:
            print(
                f"IDLE_READY ring={args.ring} idle_s={idle:.0f} load={load} "
                f"waiting={waiting} queued={queued} last_request_finished_at={w.get('last_request_finished_at')}",
                flush=True,
            )
            return 0

        if args.once:
            print(
                f"NOT_IDLE ring={args.ring} idle_s={idle if idle is None else round(idle)} "
                f"load={load} waiting={waiting} queued={queued} healthy={healthy}",
                flush=True,
            )
            return 3

        if time.monotonic() - last_notice >= args.notice_every:
            last_notice = time.monotonic()
            print(
                f"[{now.isoformat(timespec='seconds')}] ring={args.ring} "
                f"idle_s={idle if idle is None else round(idle)} load={load} "
                f"waiting={waiting} queued={queued} healthy={w.get('is_healthy')} "
                f"active_s={active} declined={declined}",
                flush=True,
            )

        if time.monotonic() - started > args.max_wait:
            print("IDLE_TIMEOUT", flush=True)
            return 3
        time.sleep(args.poll)


if __name__ == "__main__":
    raise SystemExit(main())
