# Audio samples (A/B)

Both clips read the same held-out sentence:
> "Please read out the last four digits of the reference number on your screen."

- `ours_voice.wav`   — Kokoro with the delivered `voice.pt`  (held-out similarity 0.654)
- `baseline.wav`     — best single stock voice `zm_yunxia`    (held-out similarity 0.590)

Our voice is both closer to the target speaker and cleaner (spectral flatness 0.135 vs
0.315; the baseline is flagged raspy). Full per-candidate table in `listening_table.md`.
The target speaker's reference clips are not redistributed here; run `download_assets.py`
to fetch the official kit if you want to compare against them.
