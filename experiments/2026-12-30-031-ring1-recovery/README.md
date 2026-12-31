# Ring 1 outage and 0.1.2 recovery — 2026-12-30 22:39Z

## Summary

Ring 1 (`ds41f-ring`, `spark-nemochonk 0.1.2`) went dark at **2026-12-30T22:39:36Z**
when the head node's own **`spark-memguard`** killed the `spark-nemochonk`
container. It was an automatic low-memory action, not a model/MTP failure, Python
exception, container OOM, or operator/agent command.

Map: `spark-memguard` is a host-level safety guard installed with the recipe. It
ran in `steady` mode with a 2 GiB kill line and a 3 GiB warning line. At
22:39:35Z head `MemAvailable` fell to 1,880,320 KiB (1.79 GiB), below the
2,097,152 KiB kill line, so the guard sent SIGKILL to the head container.

## Timeline (UTC)

| Time | Event |
|---|---|
| 17:55:30 | `spark-nemochonk:0.1.2` started on all three ranks via `ref-012`; healthy baseline followed. |
| 22:39:35.283 | Head logged successful `GET /v1/models` and `POST /v1/chat/completions` (200 OK). |
| 22:39:35.392 | `spark-memguard`: `killing spark-nemochonk during steady: MemAvailable 1880320 KiB below 2097152 KiB ... previous sample 2936000 KiB 2s earlier`. |
| 22:39:35.414 | Docker `container kill` event, signal 9. |
| 22:39:36.768 | Head container exited 137 (`OOMKilled=false`). |
| ~22:39:36+ | Ranks 1 and 2 remained running; their logs filled with TCPStore `Broken pipe`/`store unavailable` because rank 0's TCPStore vanished. |
| 22:39:36+ | Stargate reported `ds41f-ring` unhealthy (not drained); user-originated requests got `502 upstream connection failed` then `503 no healthy serving ring matches model 'NemoChonkFlash'`. |
| 22:50:32 | Recovery started from `ref-012`: `python bin/spark --cluster-config config/cluster.json cluster start --replace --apply`. |
| 22:52:58 | All three ranks running `spark-nemochonk:0.1.2`; `/health` and `/v1/models` 200; Stargate worker healthy. |

## Why the user saw 502/503

The coding agent's request reached Stargate, whose Ring 1 backend had just been
killed. Stargate first returned a gateway 502 for the failed upstream connection,
then 503 `no_healthy_workers`/no healthy serving ring. The agent's workspace and
file edits are client-side and were not lost by this outage; only inference was
unavailable until recovery.

## Recovery verification

- Head container started `2026-12-30T22:50:43Z`; ranks 1/2 started at
  `22:50:39Z`/`22:50:38Z`.
- `bin/spark status`: all ranks running, API `/health` HTTP 200.
- Stargate `ds41f-ring`: `is_healthy=true`, `drained=false`,
  `operator_paused=false`, `gateway_drained=false`.
- A tiny end-to-end direct completion returned HTTP 200 in 0.33 s
  (20 prompt / 8 completion tokens; all 8 were reasoning tokens, so content was
  empty by design).

## Open reliability issue

Head memory headroom is normally very close to the guard line. The same guard
killed the head during steady operation on 2026-12-28 at MemAvailable
2,060,544 KiB and 2,072,192 KiB (only ~25–36 MiB below the kill line), and
logged 3 GiB warning crossings during this incident. This outage was therefore
a guard false-positive/too-tight-threshold event under normal long-context
service, not a crash loop. Any remedy must reduce head memory pressure or tune
the guard with evidence; simply raising the kill line without memory headroom
evidence would risk a host-level UMA lockup.

## Artifacts

- `pre_restart_evidence.txt` — status, exit code, Docker kill event, last API logs.
- `memguard_kill_evidence.txt` — syslog excerpt, meminfo at kill, inspect JSON.
- `cluster_start_012_recovery_2250.log` — restart launch log.
- `post_restart_check_2253.txt` — post-recovery status, image tags, Stargate state.
- `../2026-12-30-031-live-profile/` — pre-outage passive workload baseline for comparison.
