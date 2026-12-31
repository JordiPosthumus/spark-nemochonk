# Incident: Ring 1 head killed by the 2 GiB memory guard (2026-12-31 03:04Z)

**Summary:** Production Ring 1 (`spark-nemochonk:0.1.2`) lost its head container
at 03:04:08Z because its existing `scripts/memguard.sh` hard-stop guard observed
MemAvailable below the configured 2 GiB kill line. The guard first warned at
3 GiB and then SIGKILLed the head container. Spark4 and Spark5 worker containers
remained running. The API became unreachable, StarGate marked the ring unhealthy
and rejected work with `no_healthy_workers`. I restored `0.1.2` from `ref-012`
and readmitted Ring 1; it was healthy again by 03:07:53Z.

**This was not caused by the round-5 candidate or by an experiment arm.** No
candidate was built, loaded, or booted, and no drain/benchmark was run. Ring 1
was still serving production `0.1.2`; the only round-5 activity was read-only
observation (HTTP `/health`, `/metrics`, `workers.sh status/jobs`, SSH
`docker inspect`/logs/evidence). The guard that fired is the pre-existing
production guard; the round-5 guard-status/readiness changes were not deployed
to the running ring.

## Timeline (UTC)

| Time | Event |
|---|---|
| 22:50:43Z | Head `spark-nemochonk` container started (production `0.1.2`). |
| 03:03:22Z (host local 23:03:22 AST) | Guard logged warning: `MemAvailable 3079808 KiB below the 3145728 KiB warn line (kill line 2097152 KiB)`. |
| 03:04:06.9Z | Last Ring 1 request finished at the gateway (`last_request_finished_at`). |
| 03:04:08Z | Guard observed MemAvailable below 2 GiB and SIGKILLed the head container; guard exited 1. `docker inspect`: `Status=exited`, `ExitCode=137`, `OOMKilled=false`. |
| 03:04:21Z | StarGate rejected a request with `no_healthy_workers` (`no_ready_worker`). |
| 03:04:43Z | Read-only check: head exited; Spark4/Spark5 containers still running; Ring 1 `is_healthy=false`; `/health` connection refused. |
| 03:05:25Z | Restore started: stopped remaining rank containers/guards, then started `0.1.2` from `ref-012`. |
| ~03:07Z | `cluster READY`; `/health` HTTP 200; MemAvailable 5.1 GiB (head), 6.2 GiB (Spark4), 6.5 GiB (Spark5). |
| 03:07:53Z | Ring 1 resumed at StarGate; `is_healthy=true`, `load=0`, `queued=0`; Ring 2 remained healthy and untouched. |

## Guard evidence (read-only, head node)

Latest evidence directory:
`/var/log/spark-memguard/spark-nemochonk-20261231T030408Z/` (mode 700; contains
`meminfo.txt`, `ps-rss.txt`, `inspect.json`, `container.log`; container log may
contain user traffic and is **not** copied into the repository).

`meminfo.txt` snapshot at the kill:

```
MemTotal:       129733248 kB
MemFree:          1370496 kB
MemAvailable:     2085120 kB   # below 2 GiB = 2,097,152 KiB
Cached:           2647872 kB
SwapCached:        190720 kB
AnonPages:        8717952 kB
Shmem:            1361408 kB
SReclaimable:      537024 kB
SUnreclaim:       1740544 kB
```

`inspect.json`: `Status=exited`, `Running=false`, `ExitCode=137`,
`OOMKilled=false`, `StartedAt=2026-12-30T22:50:43Z`,
`FinishedAt=2026-12-31T03:04:08Z`.

Journal (`spark-nemochonk-memguard.service`): warn line at 23:03:22 host local (03:03:22Z), then
`Main process exited, code=exited, status=1/FAILURE` at 23:04:08 host local (03:04:08Z). The
guest `dmesg` grep for OOM/killed-process lines returned nothing; the SIGKILL
was issued by the memguard script, not the kernel OOM killer.

## What this confirms and what it does not

- Confirms the 3 GiB warning and 2 GiB hard-stop guard is active on production
  `0.1.2` and kills the container rather than allowing memory exhaustion.
- Does not identify what consumed memory. The user session was active
  immediately before the kill; the head container had been running about 4 h
  13 min. `AnonPages`/`Shmem`/`Unreclaim` in the snapshot are host-wide values,
  and the top host RSS list is dominated by infrastructure processes, so the
  consumer cannot be attributed from this evidence alone.
- Worker containers survived the head exit because the guard only kills the
  local container; the ring could not serve without the head.
- The 10-minute idle gate was **not** satisfied by this outage, and the outage
  was not used as an experiment window. Production was restored first.
- The guard's evidence directory is left intact on Spark6-lan for inspection.

## Follow-up actions

1. After restoration, wait for a fresh 10-minute continuous Ring 1 idle proof
   before any experiment start; the watcher was restarted and filters Ring 2
   jobs out (see `ROUND5_IMPLEMENTATION_NOTES.md`).
2. The round-5 `guard_readiness`/status work would have made the guard's
   heartbeat and container identity queryable, but it is not on production
   `0.1.2`; a future boot of the candidate will exercise it.
3. Do not weaken the 2 GiB hard stop or 3 GiB warning as part of performance
   work. If the user wants to investigate what drove head memory toward the
   kill line, use the passive observer/pressure telemetry in the next authorized
   window.
