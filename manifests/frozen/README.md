# Frozen Candidates (`spark-nemochonk`)

One immutable JSON manifest per frozen candidate (`candidate-1.json`, `candidate-2.json`, ...): a verified merged milestone that passed offline `0-ULP` unit tests, live accuracy gates (`tools/gate/toolcalls.py` and `tools/needle.py`), and cold-start 2-boot / interleaved `A-B-A` qualification on DGX Spark hardware.

Modeled on Christopher Owen's [`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f) frozen-candidate workflow; see [`docs/candidate-process.md`](../../docs/candidate-process.md). Once written, a frozen candidate manifest is never edited — later rounds add `candidate-<N+1>.json`.
