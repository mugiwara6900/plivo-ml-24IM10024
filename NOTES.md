# NOTES

**Fitness function.** `fitness = mean Resemblyzer similarity (over 2 held-out-style sentences) − λ_m·manifold_penalty − λ_q·flatness_penalty`, where `manifold_penalty` is a soft 3σ hinge in a whitened-PCA space of the 54 real stock timbres and `flatness_penalty` penalises spectral flatness (raspiness) above the base voice — together these are the ASR-free intelligibility guard that stops the search drifting into artifact audio the embedding loves and ears reject.

**Structural idea (hint b, investigated).** Kokoro's 256-dim style splits into a timbre half `[:128]` (decoder) and a prosody half `[128:]` (predictor → duration/F0/energy). Investigation showed **both halves carry speaker identity for Resemblyzer** — not just timbre — so I optimise them separately: **timbre is searched continuously** with CMA-ES in the PCA subspace, applied as a uniform shift across all 510 rows (so gains survive unseen sentence lengths), and **prosody is selected discretely** over clean, intelligible stock voices (it can't be freely searched without risking the WER gate, but choosing a grade-A voice's prosody is safe).

**Method.** After first setting the frozen model to `eval()` — Kokoro ships in training mode with dropout on, which made synthesis stochastic (fitness noise ~0.01) and dirtier; `eval()` cut noise ~10× and cleaned the audio — CMA-ES ran 204 evaluations, then `finalize.py` grids the top timbre candidates against the prosody donors on held-out sentences.

**Best result.** Delivered voice = winner timbre + `af_heart` prosody. Held-out similarity **0.680 vs baseline 0.588 (+0.092, +16%)** on the validation set and **0.721 vs 0.602 (+0.119, +20%)** on a second fresh test set; robust under dropout-on (**0.678 vs 0.590**), and *cleaner* than the baseline (spectral flatness 0.114 vs 0.307; baseline flagged raspy), with sane predicted durations — so the WER gate is comfortably clear.

**Key finding.** Freezing prosody to the similarity-ranked blend (`zm_yunxia`) was leaving ~0.05 similarity on the table; `af_heart`'s prosody, though its own timbre scores poorly, produces cleaner, better-aligned speech that the embedding rewards.

**Where similarity plateaued.** Around held-out ~0.68–0.72; the winner is chosen by held-out generalisation, not the search-set peak (which reached 0.73).

**Why it plateaued.** The ceiling is set by the fixed Kokoro decoder: the Indian-English target's timbre and accent lie partly outside the region the 54 (mostly non-Indian) stock voices span, so pushing higher means leaving the real-voice manifold — exactly where the manifold and flatness penalties (and a human ear) reject the audio. The plateau is the boundary between "still a real-sounding voice" and "embedding-pleasing artifact," and we stop on the good side of it.
