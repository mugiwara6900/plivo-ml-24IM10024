"""Voice search: rank -> convex-blend -> decoupled PCA timbre refinement (CMA-ES).

Runs autonomously and checkpoints everything. Typical:
    python search.py --budget 150               # ~30-45 min on CPU
    python search.py --smoke                     # tiny, just proves it runs

Outputs (in --outdir, default ./artifacts):
    voice_scores.json      per-stock-voice similarity (Stage 0 ranking / baseline)
    blend_best.pt          best convex blend (Stage 1) — also the timbre/prosody base
    candidate_final.pt     best tensor found (Stage 2)
    archive.json           top candidates (whitened z coords + metrics)
    runs.jsonl             structured log for RUNLOG.md
    listen_*.wav           audio checkpoints for the human spot-check
"""
import argparse
import json
import os
import time

import numpy as np
import soundfile as sf
import torch

import synth
import voicelib as vl

# search set (domain-matched, varied length) — kept DISTINCT from select.py's validation set
SEARCH_SENTENCES = [
    "Could you please tell me a little more about the issue you are seeing today?",
    "The delivery should arrive between nine thirty and eleven tomorrow morning.",
]

LOG_FH = None


def log(msg, rec=None):
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)
    if rec is not None and LOG_FH is not None:
        rec = {"t": ts, **rec}
        LOG_FH.write(json.dumps(rec) + "\n")
        LOG_FH.flush()


# --------------------------------------------------------------- Stage 0: rank
def stage0_rank(stock, target, texts, outdir):
    path = os.path.join(outdir, "voice_scores.json")
    if os.path.exists(path):
        scores = json.load(open(path))
        log(f"stage0: loaded cached ranking ({len(scores)} voices)")
    else:
        log(f"stage0: ranking {len(stock.names)} stock voices ...")
        scores = {}
        for i, n in enumerate(stock.names):
            sims = []
            for t in texts:
                w, _ = vl.synth_dur(t, stock.voices[n])
                sims.append(vl.sim.similarity_to_target(w, target))
            scores[n] = float(np.mean(sims))
            if (i + 1) % 10 == 0:
                log(f"  ...{i+1}/{len(stock.names)}")
        json.dump(scores, open(path, "w"), indent=2)
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    baseline = ranked[0][1]
    log(f"stage0: BASELINE (best single stock voice) = {baseline:.4f}  [{ranked[0][0]}]",
        rec={"stage": 0, "baseline": baseline, "top5": ranked[:5]})
    log("stage0: top 8 -> " + ", ".join(f"{n}:{s:.3f}" for n, s in ranked[:8]))
    return ranked, baseline


# ------------------------------------------------------ Stage 1: convex blend
def stage1_blend(stock, target, texts, top_names, n_random=30, seed=0):
    log(f"stage1: convex-blend search over {top_names}")
    rng = np.random.default_rng(seed)

    def blend_fit(weights):
        v = vl.convex_blend(stock.voices, top_names, weights)
        sims = [vl.sim.similarity_to_target(vl.synth_dur(t, v)[0], target) for t in texts]
        return float(np.mean(sims)), v

    # seed with each pure top voice + naive uniform
    best_w, best_f, best_v = None, -1e9, None
    trials = [np.eye(len(top_names))[i] for i in range(len(top_names))]
    trials.append(np.ones(len(top_names)))
    for _ in range(n_random):
        trials.append(rng.dirichlet(np.ones(len(top_names)) * 0.5))
    for w in trials:
        f, v = blend_fit(w)
        if f > best_f:
            best_w, best_f, best_v = w, f, v
            log(f"stage1: new best blend {np.round(w/ w.sum(),2)}  sim={f:.4f}")
    log(f"stage1: best blend sim = {best_f:.4f}",
        rec={"stage": 1, "sim": best_f, "weights": (best_w / best_w.sum()).tolist(),
             "names": top_names})
    return best_v, best_f


# --------------------------------------------------- Stage 2: CMA timbre search
def stage2_cma(stock, base_tensor, target, texts, budget, outdir,
               lam_m=0.02, lam_q=0.5, sigma0=0.4, seed=0, listen_every=25):
    fit = vl.Fitness(stock, base_tensor, target, texts, lam_m=lam_m, lam_q=lam_q)
    u0 = vl.base_timbre_mean(base_tensor)
    z0 = stock.z_from_u(u0)
    f0, i0 = fit.evaluate(u0)
    log(f"stage2: start sim={i0['sim']:.4f} fit={f0:.4f} penM={i0['pen_m']:.3f} "
        f"penQ={i0['pen_q']:.4f} baseFlat={fit.base_flat:.4f}",
        rec={"stage": 2, "event": "start", **{k: i0[k] for k in ('fit','sim','pen_m','pen_q')}})

    archive = [(f0, i0["sim"], z0.tolist())]
    best_f, best_u, best_i = f0, u0.copy(), i0

    try:
        import cma
        es = cma.CMAEvolutionStrategy(z0.tolist(), sigma0,
                                      {"maxfevals": budget, "seed": seed,
                                       "verbose": -9})
        engine = "cma"
    except Exception as e:                                   # offline fallback
        log(f"stage2: cma unavailable ({e}); using annealed random-walk")
        es, engine = None, "randwalk"

    n = 0
    if engine == "cma":
        while not es.stop() and n < budget:
            Z = es.ask()
            fits = []
            for z in Z:
                u = stock.u_from_z(z)
                f, info = fit.evaluate(u)
                fits.append(-f)                              # CMA minimises
                n += 1
                archive.append((f, info["sim"], list(z)))
                if f > best_f:
                    best_f, best_u, best_i = f, u.copy(), info
                    log(f"stage2: eval {n:4d}  *best* fit={f:.4f} sim={info['sim']:.4f} "
                        f"penM={info['pen_m']:.2f} penQ={info['pen_q']:.4f}",
                        rec={"stage": 2, "eval": n, "fit": f, "sim": info["sim"],
                             "pen_m": info["pen_m"], "pen_q": info["pen_q"]})
                if n % listen_every == 0:
                    _dump_listen(base_tensor, best_u, outdir, n)
            es.tell(Z, fits)
    else:
        rng = np.random.default_rng(seed)
        z = z0.copy(); step = sigma0
        while n < budget:
            cand = z + step * rng.standard_normal(len(z))
            u = stock.u_from_z(cand)
            f, info = fit.evaluate(u); n += 1
            archive.append((f, info["sim"], list(cand)))
            if f > best_f or rng.random() < 0.05:            # greedy + rare sideways
                z = cand
                if f > best_f:
                    best_f, best_u, best_i = f, u.copy(), info
                    log(f"stage2: eval {n:4d}  *best* fit={f:.4f} sim={info['sim']:.4f}",
                        rec={"stage": 2, "eval": n, "fit": f, "sim": info["sim"]})
            step *= 0.995                                    # anneal
            if n % listen_every == 0:
                _dump_listen(base_tensor, best_u, outdir, n)

    # save final + archive
    final = vl.assemble(base_tensor, best_u)
    torch.save(final, os.path.join(outdir, "candidate_final.pt"))
    archive.sort(key=lambda a: a[0], reverse=True)
    json.dump({"best_fit": best_f, "best_sim": best_i["sim"],
               "top": [{"fit": a[0], "sim": a[1], "z": a[2]} for a in archive[:15]]},
              open(os.path.join(outdir, "archive.json"), "w"), indent=2)
    _dump_listen(base_tensor, best_u, outdir, "final")
    log(f"stage2: DONE best fit={best_f:.4f} sim={best_i['sim']:.4f} (evals={n})",
        rec={"stage": 2, "event": "done", "fit": best_f, "sim": best_i["sim"], "evals": n})
    return final, best_i


def _dump_listen(base_tensor, u, outdir, tag):
    v = vl.assemble(base_tensor, u)
    w, _ = vl.synth_dur(SEARCH_SENTENCES[0], v)
    p = os.path.join(outdir, f"listen_{tag}.wav")
    sf.write(p, w, vl.SR)
    log(f"  -> wrote {p}")


# ------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="artifacts")
    ap.add_argument("--budget", type=int, default=150, help="Stage-2 CMA evaluations")
    ap.add_argument("--topk", type=int, default=6, help="voices in the blend pool")
    ap.add_argument("--k", type=int, default=16, help="PCA dims")
    ap.add_argument("--lam_m", type=float, default=0.02)
    ap.add_argument("--lam_q", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="tiny budget sanity run")
    args = ap.parse_args()

    if args.smoke:
        args.budget, args.topk = 6, 3

    os.makedirs(args.outdir, exist_ok=True)
    global LOG_FH
    LOG_FH = open(os.path.join(args.outdir, "runs.jsonl"), "a")

    t0 = time.time()
    log(f"=== search start  budget={args.budget} topk={args.topk} k={args.k} "
        f"lam_m={args.lam_m} lam_q={args.lam_q} seed={args.seed} ===")
    log(f"kokoro_dir={vl.kokoro_dir()}  reference_dir={vl.reference_dir()}")

    stock = vl.Stock(k=args.k)
    target = vl.target_embedding(os.path.join(args.outdir, "target_emb.npy"))

    ranked, baseline = stage0_rank(stock, target, SEARCH_SENTENCES, args.outdir)
    top_names = [n for n, _ in ranked[:args.topk]]

    blend, blend_sim = stage1_blend(stock, target, SEARCH_SENTENCES, top_names,
                                    seed=args.seed)
    torch.save(blend, os.path.join(args.outdir, "blend_best.pt"))
    log(f"stage1: blend sim={blend_sim:.4f} vs baseline {baseline:.4f} "
        f"(+{blend_sim-baseline:+.4f})")

    final, info = stage2_cma(stock, blend, target, SEARCH_SENTENCES, args.budget,
                             args.outdir, lam_m=args.lam_m, lam_q=args.lam_q,
                             seed=args.seed)

    log(f"=== SUMMARY  baseline={baseline:.4f}  blend={blend_sim:.4f}  "
        f"final_sim={info['sim']:.4f}  gain=+{info['sim']-baseline:.4f}  "
        f"elapsed={ (time.time()-t0)/60:.1f}min ===",
        rec={"event": "summary", "baseline": baseline, "blend": blend_sim,
             "final_sim": info["sim"], "gain": info["sim"] - baseline})


if __name__ == "__main__":
    main()
