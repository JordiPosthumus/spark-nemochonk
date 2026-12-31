# 039 — S / S+G confirmation screen (staged)

038 showed that adding `SM121_MOE_ROUTER=0` to S (`SM121_SPARSE_MQA=0`)
regressed sampled c1 from 33.80 (035) back to ~31.4, while adding
`SM121_GDP=0` improved c4/c8/c16 without changing c1. `CERT2_FUSED_PIPELINE=0`
gave a small c8 gain. This short screen repeats S alone and tests S+G and
S+G+F on the same `sampled` suite with a same-window A0 `0.1.2` reference.

Arms and configs are doctor-validated (`config/arm-039-*.local.json`). Run only
when Ring 1 is available; the window restores `0.1.2` and verifies readmission.
