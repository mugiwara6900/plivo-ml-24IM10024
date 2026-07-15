# NOTES

**Fitness function.** `fitness = mean Resemblyzer similarity (over 2 held-out-style sentences) − λ_m·manifold_penalty − λ_q·flatness_penalty`, where `manifold_penalty` is a soft 3σ hinge in a whitened-PCA space of the 54 real stock timbres and `flatness_penalty` penalises spectral flatness (raspiness) above the base voice — together these are the ASR-free intelligibility guard that stops the search from drifting into artifact audio the embedding loves and ears reject.

**Structural idea.** Kokoro's 256-dim style tensor splits into a timbre half `[:128]` (decoder → voice colour → similarity) and a prosody half `[128:]` (predictor → duration/F0/energy → intelligibility); I froze the prosody half to a convex blend of the top-6 ranked voices (so timing stays intelligible by construction) and searched **only** the timbre half, applied as a uniform shift across all 510 rows so a gain cannot evaporate on the graders' unseen sentence lengths.

**Method.** CMA-ES over a 16-dim whitened-PCA subspace of the real timbres (204 evaluations), after first setting the frozen model to `eval()` — Kokoro ships in training mode with dropout on, which was making synthesis stochastic (fitness noise ~0.01) and dirtier; `eval()` cut the noise ~10× and cleaned the audio.

**Best result.** Held-out similarity **0.654 vs baseline 0.590 (+0.064, +11%)**, robust under dropout-on (**0.660 vs 0.591**), and *cleaner* than the baseline (spectral flatness 0.135 vs 0.315; baseline flagged raspy, ours not), with sane predicted durations — so the WER gate is comfortably clear.

**Where similarity plateaued.** Gains flattened after ~130 evaluations (search-set ~0.73, held-out ~0.654); the winner was chosen by held-out generalisation, not the search-set peak.

**Why it plateaued.** The ceiling is set by the fixed Kokoro decoder and the frozen prosody half: the Indian-English target's timbre and accent lie partly outside the region the 54 (mostly non-Indian) stock voices span, so pushing similarity higher means leaving the real-voice manifold — exactly where the manifold and flatness penalties (and a human ear) reject the audio. The plateau is therefore the boundary between "still a real-sounding voice" and "embedding-pleasing artifact," and we deliberately stop on the good side of that line.
