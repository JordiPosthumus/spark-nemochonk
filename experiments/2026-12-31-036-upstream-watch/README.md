# 036 — Low-noise upstream/public activity watcher

`watch_upstream.py` is a read-only helper for the public collaboration on
[`JordiPosthumus/spark-nemochonk`](https://github.com/JordiPosthumus/spark-nemochonk).
It checks, via authenticated `gh api`:

- our public PR #1 for new comments, reviews, and commits;
- new or updated issues/PRs and new commits on our repo's default branch;
- new commits/issues/PRs on watched upstream repositories:
  - `christopherowen/spark-ds41f`
  - `getrefined/nemochonk-flash-4x-dgx-spark`
  - `local-inference-lab/b12x`

It stores a local baseline in `.state.json` (git-ignored) and prints a compact
digest only when something changed; otherwise it prints
`UPSTREAM_WATCH no_change`. It never touches Ring 1/Ring 2 or the GPU.

## Usage

Initialize the baseline once (already done at `2026-12-31T14:27:40Z`):

```bash
/Users/jordiposthumus/SparkSetup/.m3-test-venv/bin/python watch_upstream.py --force-baseline
```

Check for changes:

```bash
/Users/jordiposthumus/SparkSetup/.m3-test-venv/bin/python watch_upstream.py
```

The intended scheduled task is a 30-minute cadence that reports inline only
when `UPSTREAM_WATCH` shows `new_activity>0`. No scheduled task has been created
yet; it is pending the owner's explicit go-ahead.

## Watched targets at baseline

- `JordiPosthumus/spark-nemochonk` PR #1 (draft): no comments/reviews at baseline.
- Upstream repositories above; their latest commits/issues are recorded in
  `.state.json` at initialization time.
