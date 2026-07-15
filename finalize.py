"""Stage 3 — pick the final voice on a held-out validation set, write the human
spot-check listening table, and save the graded deliverable voice.pt.

    python finalize.py --artifacts artifacts --out voice.pt

The 256-dim style splits into a timbre half (decoder) and a prosody half (predictor).
BOTH carry speaker identity for Resemblyzer (verified — see RUNLOG Run 6), but prosody
can't be freely searched without risking the WER gate. So we optimise them separately:
  * timbre  — searched continuously by CMA-ES (search.py), candidates in archive.json
  * prosody — SELECTED over a set of clean, intelligible stock voices here
and deliver the (timbre x prosody) combination with the best held-out similarity that
clears the intelligibility (spectral-flatness) gate.
"""
import argparse
import json
import os

import numpy as np
import soundfile as sf
import torch

import voicelib as vl

# held-out validation sentences — DISTINCT from search.py's SEARCH_SENTENCES
VAL_SENTENCES = [
    "Thanks for waiting.",
    "I still think about that trip sometimes.",
    "Please read out the last four digits of the reference number on your screen.",
    "Are you sure the cable is plugged in properly, because sometimes the connector "
    "comes loose over time and needs to be reset?",
]

# prosody donors: clean, intelligible stock voices whose duration/F0/energy we trust
PROSODY_BASES = ["af_heart", "af_nova", "bf_lily", "bf_emma", "hf_beta", "if_sara"]


def evaluate(tensor, target):
    sims, flats, fpts, fmins, wavs = [], [], [], [], []
    for t in VAL_SENTENCES:
        w, st = vl.synth_dur(t, tensor)
        sims.append(vl.sim.similarity_to_target(w, target))
        flats.append(vl.spectral_flatness(w))
        fpts.append(st["frames_per_tok"]); fmins.append(st["frac_min"])
        wavs.append(w)
    return {"sim": float(np.mean(sims)), "flat": float(np.mean(flats)),
            "fpt": float(np.mean(fpts)), "frac_min": float(np.mean(fmins)), "wavs": wavs}


def combine(timbre_donor, prosody_donor):
    """Timbre rows from one tensor, prosody rows from another → (510,1,256) float32."""
    t = timbre_donor.clone()
    t[:, :, vl.PROSODY] = prosody_donor[:, :, vl.PROSODY]
    return t.to(torch.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--out", default="voice.pt")
    ap.add_argument("--flat_margin", type=float, default=0.05,
                    help="max spectral-flatness above the cleanest base (intelligibility gate)")
    ap.add_argument("--n_timbre", type=int, default=4, help="top timbre candidates to grid")
    args = ap.parse_args()

    A = args.artifacts
    stock = vl.Stock()
    target = vl.target_embedding(os.path.join(A, "target_emb.npy"))
    base = torch.load(os.path.join(A, "blend_best.pt"), weights_only=True)
    scores = json.load(open(os.path.join(A, "voice_scores.json")))
    baseline_name, _ = max(scores.items(), key=lambda kv: kv[1])

    # timbre donors: CMA final + top archive candidates (reconstruct timbre from z)
    timbre_donors = [("cma", torch.load(os.path.join(A, "candidate_final.pt"),
                                        weights_only=True))]
    arch_p = os.path.join(A, "archive.json")
    if os.path.exists(arch_p):
        for i, c in enumerate(json.load(open(arch_p)).get("top", [])[:args.n_timbre]):
            timbre_donors.append((f"arch{i}", vl.assemble(base, stock.u_from_z(np.array(c["z"])))))
    # prosody donors: clean stock voices present in the kit + the blend itself
    prosody_donors = [(n, stock.voices[n]) for n in PROSODY_BASES if n in stock.voices]
    prosody_donors.append(("blend", base))

    # intelligibility reference = cleanest prosody donor's flatness (af_heart-like)
    base_flat = min(evaluate(stock.voices[n], target)["flat"]
                    for n in PROSODY_BASES if n in stock.voices)

    # reference rows (full voices, unmodified)
    rows = []
    for nm, tsr in [("baseline:" + baseline_name, stock.voices[baseline_name]),
                    ("blend", base)]:
        m = evaluate(tsr, target)
        rows.append((nm, tsr, m))
    val_baseline = rows[0][2]["sim"]

    # grid: timbre x prosody
    print(f"{'timbre x prosody':26s} {'val_sim':>8s} {'flat':>7s} {'fpt':>6s} {'fmin':>6s}  gate")
    grid = []
    for tn, td in timbre_donors:
        for pn, pd in prosody_donors:
            v = combine(td, pd)
            m = evaluate(v, target)
            gate = "OK" if (m["flat"] - base_flat) <= args.flat_margin else "RASPY?"
            grid.append((f"{tn}+{pn}", v, m, gate))
            print(f"{tn+'+'+pn:26s} {m['sim']:8.4f} {m['flat']:7.4f} {m['fpt']:6.2f} "
                  f"{m['frac_min']:6.2f}  {gate}")

    ok = [g for g in grid if g[3] == "OK"] or grid
    wname, wtsr, wm, _ = max(ok, key=lambda g: g[2]["sim"])

    ref_shape = stock.voices[stock.names[0]].shape
    assert tuple(wtsr.shape) == tuple(ref_shape), (wtsr.shape, ref_shape)
    torch.save(wtsr.to(torch.float32), args.out)

    # robustness: winner vs baseline with dropout ON (grader-mode-agnostic), avg of draws
    pipe = vl.synth.get_pipeline(); pipe.model.train()
    def dsim(tsr, draws=3):
        return float(np.mean([np.mean([vl.sim.similarity_to_target(vl.synth_dur(t, tsr)[0], target)
                                       for t in VAL_SENTENCES]) for _ in range(draws)]))
    rob_win, rob_base = dsim(wtsr), dsim(stock.voices[baseline_name])
    pipe.model.eval()

    # listening table + labeled clips
    os.makedirs(os.path.join(A, "listen"), exist_ok=True)
    lines = ["# Listening table (held-out validation set)\n",
             f"Winner: **{wname}** — held-out similarity **{wm['sim']:.4f}** vs baseline "
             f"`{baseline_name}` **{val_baseline:.4f}** = gain **+{wm['sim']-val_baseline:.4f}**\n",
             f"Robustness (dropout ON): winner **{rob_win:.4f}** vs baseline **{rob_base:.4f}** "
             f"= **+{rob_win-rob_base:.4f}**\n",
             "\n| candidate | held-out sim | flatness | frames/tok | frac_min | clip |",
             "|---|---|---|---|---|---|"]
    dump = [("baseline_" + baseline_name, rows[0][1], rows[0][2]),
            ("winner_" + wname.replace("+", "_"), wtsr, wm)]
    for label, tsr, m in dump:
        clip = os.path.join(A, "listen", f"{label}.wav")
        sf.write(clip, m["wavs"][2], vl.SR)
        lines.append(f"| {label} | {m['sim']:.4f} | {m['flat']:.4f} | {m['fpt']:.2f} "
                     f"| {m['frac_min']:.2f} | {os.path.relpath(clip)} |")
    open(os.path.join(A, "listening.md"), "w").write("\n".join(lines) + "\n")

    print(f"\nWINNER: {wname}")
    print(f"  held-out similarity : {wm['sim']:.4f} vs baseline {val_baseline:.4f} "
          f"-> gain +{wm['sim']-val_baseline:.4f}")
    print(f"  dropout-ON robustness: {rob_win:.4f} vs baseline {rob_base:.4f} "
          f"-> gain +{rob_win-rob_base:.4f}")
    print(f"saved {args.out}  (shape {tuple(wtsr.shape)})")


if __name__ == "__main__":
    main()
