# Voice cloning in Kokoro-82M by style-tensor search

Find the frozen-model style tensor (`voice.pt`) that makes Kokoro-82M sound like the
target speaker in `reference/`. No fine-tuning, no gradients, CPU-only — we **search the
voice space**. Resemblyzer is the only pretrained helper used.

## Quick start (clone-and-run)

```bash
python3.11 -m venv env && source env/bin/activate      # Python 3.10–3.12
pip install -r requirements.txt
python download_assets.py            # fetches Kokoro weights + 54 voices + reference/ (public release)

# hear the delivered voice on any text:
python synth.py --voice voice.pt --text "Hi there, thanks for waiting." --out demo.wav

# reproduce the full search (~30–45 min CPU) and re-pick the winner:
python search.py --budget 150
python finalize.py                   # writes voice.pt + artifacts/listening.md + clips
```

If `download_assets.py` cannot reach the release, the Kokoro **model weights** still
auto-download from HuggingFace (`hexgrad/Kokoro-82M`) on first synth; the 54 voices and
`reference/` clips live only in the kit, so place them manually in that case. If phonemization
errors mention espeak, install it system-wide (`brew install espeak-ng` / `apt install espeak-ng`)
or `python -m spacy download en_core_web_sm` if misaki asks for the spaCy model.

## What's here

| file | role |
|---|---|
| `synth.py`, `similarity.py`, `blend.py` | handout helpers (offline Kokoro wrapper, Resemblyzer scoring, naive baseline) |
| `voicelib.py` | core: timbre/prosody split, whitened-PCA subspace, fitness, tensor assembly |
| `search.py` | Stage 0 rank → Stage 1 convex blend → Stage 2 CMA-ES timbre refinement |
| `finalize.py` | Stage 3: validate on a fresh sentence set, write `voice.pt` + listening table |
| `download_assets.py` | one-command kit fetch from the public release |
| `voice.pt` | **the graded deliverable** (final style tensor) |
| `RUNLOG.md`, `NOTES.md`, `SUMMARY.html` | write-up of the search, fitness design, and results |

## Approach in one paragraph

Kokoro's 256-dim style tensor splits into a **timbre half** (`[:128]` → decoder → voice
colour, which drives Resemblyzer similarity) and a **prosody half** (`[128:]` → predictor →
duration/F0/energy, which drives intelligibility and the WER gate). We fix the prosody half
to a well-behaved convex blend of the top-ranked real voices (so timing stays intelligible
*by construction*) and search only the timbre half, in a 16-dim whitened PCA subspace of the
54 real voices, with CMA-ES. The fitness is speaker similarity minus an off-manifold penalty
and a spectral-flatness (raspiness) penalty — the ASR-free intelligibility guard that keeps
the search from drifting into embedding-pleasing garbage. See `NOTES.md` and `SUMMARY.html`.
