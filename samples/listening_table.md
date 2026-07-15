# Listening table (held-out validation set — spot-check these)

Baseline (best single stock voice `zm_yunxia`): search-set **0.6526**, held-out **0.5897**

Winner: **arch6** — held-out similarity **0.6541** vs held-out baseline **0.5897** = gain **+0.0644**

Robustness (dropout ON): winner **0.6600** vs baseline **0.5906** = **+0.0694**


| candidate | held-out sim | flatness | frames/tok | frac_min | gate | clip |
|---|---|---|---|---|---|---|
| baseline:zm_yunxia | 0.5897 | 0.3147 | 3.15 | 0.26 | RASPY? | artifacts/listen/baseline_zm_yunxia.wav |
| blend | 0.5841 | 0.2882 | 3.01 | 0.25 | OK | artifacts/listen/blend.wav |
| cma_final | 0.6413 | 0.1643 | 3.01 | 0.25 | OK | artifacts/listen/cma_final.wav |
| arch0 | 0.6404 | 0.1644 | 3.01 | 0.25 | OK | artifacts/listen/arch0.wav |
| arch1 | 0.6425 | 0.1580 | 3.01 | 0.25 | OK | artifacts/listen/arch1.wav |
| arch2 | 0.6420 | 0.1485 | 3.01 | 0.25 | OK | artifacts/listen/arch2.wav |
| arch3 | 0.6421 | 0.2004 | 3.01 | 0.25 | OK | artifacts/listen/arch3.wav |
| arch4 | 0.6328 | 0.2675 | 3.01 | 0.25 | OK | artifacts/listen/arch4.wav |
| arch5 | 0.6356 | 0.1819 | 3.01 | 0.25 | OK | artifacts/listen/arch5.wav |
| arch6 **<- winner** | 0.6541 | 0.1351 | 3.01 | 0.25 | OK | artifacts/listen/arch6.wav |
| arch7 | 0.6357 | 0.1304 | 3.01 | 0.25 | OK | artifacts/listen/arch7.wav |
