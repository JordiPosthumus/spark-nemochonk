# Ring 1 head killed by the host memory guard — 2026-12-31T16:44:27Z

**What happened:** the `Spark6-lan` head of Ring 1 (`spark-nemochonk:0.1.2`)
exited with status **137** at `16:44:27Z`, about two seconds after the last live
request completed (`16:44:25Z`). Ranks 1 and 2 (`Spark4`, `Spark5`) stayed
running. The API port became unreachable and StarGate marked `ds41f-ring`
unhealthy (`ECONNRESET`).

**Cause: host memguard, not a kernel OOM.** The Docker state reports
`OOMKilled=false`, `ExitCode=137`; Docker recorded `container kill signal=9`.
A memguard evidence directory was written on Spark6:

`/var/log/spark-memguard/spark-nemochonk-20261231T164427Z/`

The captured `/proc/meminfo` at the kill shows **`MemAvailable: 1,712,128 kB`
(1.63 GiB)**, below the steady memguard threshold of **3 GiB**. The guard sends
SIGKILL to protect the host; its evidence copy is preserved on Spark6 (the raw
container log contains user traffic and is intentionally not copied into the
public repo). Local copies of the non-sensitive metadata (`meminfo.txt`,
`ps-rss.txt`, `inspect.json`) are under `raw/outage_1644/memguard_evidence/`.

**What the ring was doing:** passive telemetry before the kill showed a live
**~1M-token c1 workflow** with 99.7% prefix-cache hit, 76% KV-cache occupancy,
and 1.47 accepted MTP tokens/draft. Idle head `MemAvailable` after the 15:58
restore was ~4.8 GiB; the live 1M request then consumed roughly **3.1 GiB** of
head memory and crossed the 3 GiB guard. This is a real operational risk for the
1M-context workload, not a benchmark artefact. Canonical 128k benchmarks do not
exercise this memory point.

**Recovery:** at `16:53:14Z` `restore_reference.sh` stopped the remaining
containers, restarted `spark-nemochonk:0.1.2` from `ref-012`, verified all three
rank image digests and `version=0.1.2`, confirmed `/health` 200, and resumed
Ring 1 (`drained=false`, `gateway_drained=false`, `is_healthy=true`). Ring 2 was
untouched. The idle watcher for 039 was stopped before restoring so it could not
re-drain the ring while the owner recovers.

**Next decision for the owner:** the production 0.1.2 recipe at production
sizing (16 seqs / 9.26 GiB KV) has only ~1.8 GiB of idle headroom above the
3 GiB guard. Options to evaluate separately:

1. Reduce the KV pool / max sequences or otherwise lower the 1M-context peak
   (must still support ~1M-token prompts).
2. Validate whether a candidate image has lower peak memory at 1M context.
3. Change the guard threshold only with explicit owner approval; the guard is
   doing what it was designed to do.

Any qualification should include a 1M-context memory check, not just 128k
throughput.
