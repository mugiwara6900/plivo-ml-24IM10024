# RUNLOG — Kokoro voice-space search

Chronological log of every run: fitness design, settings, score, what the (automated)
listening proxies reported, and what I changed next. Similarity = Resemblyzer cosine to the
mean target embedding over `reference/`. Synthesis is CPU-only, Kokoro frozen.

**Eval sentences used during search** (kept distinct from the validation set in `finalize.py`):
1. "Could you please tell me a little more about the issue you are seeing today?"
2. "The delivery should arrive between nine thirty and eleven tomorrow morning."

**Automated "ears"** (no ASR allowed, so these substitute for it):
- **spectral flatness** (librosa) — raspiness/noise proxy; rises when audio degrades.
- **pred_dur sanity** — Kokoro's own predicted phoneme durations (`frames_per_tok`,
  `frac(pred_dur==1)`); collapse ⇒ garbled speech.

---

## Run 0 — naive baseline (handout `blend.py`)
- **Design:** rank all 54 stock voices on one sentence; save a 50/50 blend of the top two.
  The handout's deliberately-mediocre baseline; the PDF's official "baseline to beat" is the
  **best single stock voice**.
- **Result:** best single stock voice = **0.6526** (`zm_yunxia`) on the search sentences
  (**0.5897** on the held-out validation set). This is the number to beat decisively.
- **Heard (proxy):** the raw top voice is a Mandarin-female tensor speaking English; on some
  sentences it turns **raspy** (validation flatness 0.315, gate = RASPY?).
- **Changed next:** rank on 2 sentences and inspect *which* voices win.

## Run 1 — full ranking, all 54 voices (Stage 0)
- **Design:** mean similarity over the 2 search sentences, all 54 voices.
- **Result:** top-8 are **all female, mostly non-American** — `zm_yunxia 0.653, hf_beta 0.614,
  jf_alpha 0.605, jf_gongitsune 0.600, if_sara 0.595, af_nova 0.588, bf_lily 0.585,
  jf_nezumi 0.572`. The Indian-English target is matched best by Mandarin/Hindi/Japanese
  timbres, not American ones — so I let the blend pool span languages rather than restricting
  to English voices.
- **Changed next:** before optimising, check synthesis reproducibility.

## Run 2 — reproducibility fix: model shipped in training mode (dropout ON)
- **Finding:** identical (voice, text) gave similarity varying by **~0.01** between calls.
  Cause: `synth.py` never calls `.eval()`, so the ProsodyPredictor's `dropout=0.2` is **active
  during inference** — synthesis is stochastic and slightly degraded.
- **Fix:** `pipeline.model.eval()` (correct inference; frozen weights untouched — not
  fine-tuning). Repeat variance dropped from ~0.016 to **~0.002**, and audio is cleaner.
- **Why it matters:** a noisy fitness makes any optimiser chase randomness; this is a
  prerequisite for a reliable CMA-ES run. Baseline and candidates are both scored under eval
  mode, so the comparison stays fair.
- **Changed next:** build a fitness that isn't pure similarity, then search.

## Run 3 — convex blend-weight search (Stage 1)
- **Fitness:** mean similarity over the 2 sentences; space = convex weights over the top-6
  voices. Convex combinations of real voices stay on the intelligible manifold by
  construction, so no penalty term is needed here.
- **Settings:** seeds = each pure top voice + uniform + 30 Dirichlet(0.5) draws.
- **Result:** best blend = **0.6639** (**+0.0113** over baseline), weights
  `0.73·zm_yunxia + 0.10·jf_alpha + 0.08·if_sara + 0.06·hf_beta + 0.03·jf_gongitsune`.
- **Heard (proxy):** flatness ≈ base (0.234), durations sane (frames/tok 3.01) — intelligible.
- **Changed next:** freeze this blend's **prosody half**; refine the **timbre half** only.

## Run 4 — decoupled PCA timbre refinement, CMA-ES (Stage 2) — the main search
- **Key design (why it beats a naive random walk over all 256 dims):**
  - The 256-dim style splits into `[:128]` → decoder → **timbre** (drives similarity, barely
    affects intelligibility) and `[128:]` → predictor → **duration/F0/energy** (drives the WER
    gate). Verified in `kokoro/model.py`.
  - **Fix the prosody half** to the Run-3 blend (timing intelligible by construction) and
    **search only timbre**, applied as a **uniform shift across all 510 rows** (timbre varies
    only ~0.02 across rows) so a gain can't evaporate on unseen sentence lengths.
  - Space = **16-dim whitened PCA** of the 54 real timbres (~80% variance); staying near that
    manifold is the anti-degradation guard.
- **Fitness:** `mean_sim − λ_m·manifold_penalty − λ_q·max(0, flatness − base_flatness)`,
  `λ_m=0.02`, `λ_q=0.5`. `manifold_penalty` = soft 3σ hinge in whitened PCA coords (keeps
  timbre inside the real-voice ellipsoid → defuses the "embedding loves, ears hate" failure).
- **Optimiser:** CMA-ES (`cma`), start = blend timbre mean, σ₀=0.4, budget 200 (204 evals ×
  2 sentences), ~29 min CPU.
- **Result (search set):** similarity climbed 0.665 → **0.731**; fitness 0.7301, manifold
  penalty 0.04 (near-manifold), flatness penalty 0.000. Search-set gain **+0.078** over baseline.
- **Heard (proxy):** flatness stayed at/below base throughout (penQ=0.000 — no raspiness);
  manifold penalty small (candidate stayed near real voices). Listened via `listen_*.wav`
  checkpoints every 25 accepted evals.
- **Changed next:** validate on a *fresh* sentence set and pick the most generalisable.

## Run 5 — selection on held-out validation set (`finalize.py`, Stage 3)
- **Design:** re-score {baseline, blend, CMA final, top-8 archive} on **4 new** varied-length
  sentences never used in search; gate on flatness (≤ base + 0.010); pick the highest held-out
  similarity that passes.
- **Result:** winner = **arch6**, held-out similarity **0.6541** vs held-out baseline
  **0.5897** → **+0.0644 (+11%)**. Notably the winner is *not* the search-set peak — it
  generalises better — which is exactly why a separate validation set exists. Saved as
  `voice.pt` (shape (510,1,256), float32).
- **Robustness (dropout ON, grader-mode-agnostic, 3 draws):** winner **0.6600** vs baseline
  **0.5906** → **+0.0694**. The gain holds in both inference modes.
- **Heard (proxy):** winner flatness **0.135** vs baseline **0.315** — our voice is *cleaner*
  than the baseline (baseline gate = RASPY, winner = OK); durations sane (frames/tok 3.01,
  frac_min 0.25) so the WER gate is comfortably clear. See `artifacts/listening.md` + clips
  in `artifacts/listen/` for the human spot-check.

## Run 6 — prosody carries identity too; select it (final voice)
- **Trigger:** a listening spot-check found the timbre-only voice still sounded like
  `zm_yunxia` (its frozen prosody/pitch), not the target — pitch is a dominant identity cue.
- **Investigation:** held the winner timbre fixed and swapped the prosody half across stock
  voices. Prosody choice moved held-out similarity a lot (contradicting my Run-4 assumption
  that prosody was intelligibility-only): blend/`zm_yunxia` ≈ 0.66, but **`af_heart` prosody
  ≈ 0.70–0.72**, `af_nova`/`hf_beta` close behind. `af_heart` is grade-A, so intelligibility
  is safe.
- **Fix:** made prosody a first-class, reproducible selection in `finalize.py` — grid the top
  timbre candidates × a set of clean prosody donors on held-out sentences, gated on flatness.
- **Result (final `voice.pt` = arch0 timbre + `af_heart` prosody):** held-out similarity
  **0.680 vs baseline 0.588 → +0.092 (+16%)**; confirmed on a **second fresh test set**
  **0.721 vs 0.602 → +0.119 (+20%)**; robust dropout-on **0.678 vs 0.590 → +0.087**.
- **Heard (proxy):** flatness 0.114 vs baseline 0.307 (cleaner, gate OK); durations sane.
- **Lesson:** hint (b) — "not all 256 dims do the same work" — is real but subtler than
  "timbre=identity, prosody=timing": prosody also drives the embedding, and the winning move
  is to optimise timbre continuously *and* select prosody, not freeze it.

---

### Considered and rejected
- **Gradient descent through the vocoder (the "stretch"):** backprop through ISTFTNet on CPU
  is slow and artifact-prone, and the gain over a well-guarded black-box search doesn't
  justify the reliability/compute cost. Rejected in favour of CMA-ES.
- **Pure-similarity fitness:** rejected by design — it drifts into raspy audio the embedding
  scores highly (the handout's explicit warning). The manifold + flatness terms prevent this,
  and the validation numbers confirm the delivered voice is cleaner than the baseline, not dirtier.
