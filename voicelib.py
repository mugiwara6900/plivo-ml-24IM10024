"""Shared library for the Kokoro voice-search pipeline.

Design (see NOTES.md / SUMMARY.html):
  * The 256-dim Kokoro style tensor splits into two functional halves:
      [:128] -> decoder  -> TIMBRE / voice colour   (drives Resemblyzer similarity)
      [128:] -> predictor-> DURATION / F0 / energy  (drives intelligibility / WER gate)
    Verified in kokoro/model.py: `s = ref_s[:, 128:]` feeds the predictor; the
    decoder receives `ref_s[:, :128]`.
  * A voice tensor is 510 rows x 1 x 256; a text uses exactly ONE row (by phoneme
    count). Timbre barely varies across rows (std ~0.02) so we shift it UNIFORMLY
    across all rows -> a gain never evaporates on unseen sentence lengths. Prosody
    varies across rows (std ~0.06) and is length-appropriate, so we KEEP a base
    voice's per-row prosody untouched -> intelligibility timing is fixed by
    construction at the base voice's (intelligible) level.
  * We therefore search only the timbre half, in a whitened PCA subspace of the 54
    real stock timbres. Staying near that manifold is what stops the search from
    drifting into raspy, embedding-pleasing audio (the failure the handout warns of).
"""
import glob
import os

import numpy as np
import torch

import synth
import similarity as sim

# ----------------------------------------------------------------------------- paths
def kokoro_dir():
    return os.environ.get("KOKORO_DIR") or synth.KOKORO_DIR


def reference_dir():
    env = os.environ.get("REFERENCE_DIR")
    if env:
        return env
    # sibling of kokoro_assets, else ./reference
    for d in (os.path.join(os.path.dirname(kokoro_dir()), "reference"),
              "./reference", "../reference"):
        if os.path.isdir(d):
            return d
    return "./reference"


SR = synth.SR
TIMBRE = slice(0, 128)   # decoder half
PROSODY = slice(128, 256)  # predictor half


# --------------------------------------------------------------- synth + duration
_EVAL_SET = False


def _pipeline_eval():
    """Kokoro's synth.py leaves the model in training mode, so dropout (p=0.2 in the
    ProsodyPredictor) is ACTIVE during inference — this makes synthesis stochastic
    (fitness noise ~0.01) and slightly degrades audio. Setting eval() is correct,
    non-weight-modifying inference: ~10x less noise, cleaner audio. Idempotent."""
    global _EVAL_SET
    pipe = synth.get_pipeline()
    if not _EVAL_SET:
        pipe.model.eval()
        torch.manual_seed(0)
        _EVAL_SET = True
    return pipe


def synth_dur(text, voice):
    """Synthesize `text` with `voice`; return (wav float32, dur_stats dict).

    dur_stats uses Kokoro's own predicted phoneme durations (pred_dur) — our
    only-allowed, ASR-free intelligibility signal. Aggregated across chunks.
    """
    pipe = _pipeline_eval()
    v = synth.load_voice(voice)
    wavs, total_frames, n_tok, frac_min = [], 0, 0, []
    for r in pipe(text, voice=v):
        a = r.audio
        wavs.append(a if isinstance(a, torch.Tensor) else torch.tensor(a))
        pd = getattr(r, "pred_dur", None)
        if pd is not None:
            pd = pd.detach().cpu().float()
            total_frames += int(pd.sum())
            n_tok += int(pd.numel())
            frac_min.append(float((pd == 1).float().mean()))
    wav = torch.cat(wavs).detach().cpu().numpy().astype(np.float32)
    stats = {
        "frames": total_frames,
        "n_tok": n_tok,
        "frames_per_tok": (total_frames / n_tok) if n_tok else 0.0,
        "frac_min": float(np.mean(frac_min)) if frac_min else 0.0,
        "dur_s": len(wav) / SR,
    }
    return wav, stats


# ------------------------------------------------------------------- stock voices
class Stock:
    """Loads the 54 stock voices and builds the whitened-PCA timbre subspace."""

    def __init__(self, k=16):
        self.voices = synth.stock_voices()               # name -> (510,1,256)
        self.names = list(self.voices.keys())
        V = torch.stack([self.voices[n] for n in self.names]).numpy()  # [54,510,1,256]
        self.k = k
        # per-voice mean timbre over rows -> [54,128]
        self.Tm = V[..., TIMBRE].squeeze(2).mean(axis=1)
        self.mu = self.Tm.mean(0)
        X = self.Tm - self.mu
        U, S, Wt = np.linalg.svd(X, full_matrices=False)
        self.comps = Wt[:k]                    # [k,128] principal directions
        self.sigma = (S[:k] / np.sqrt(max(len(self.Tm) - 1, 1)))  # std per comp
        self.sigma = np.maximum(self.sigma, 1e-6)

    # whitened PCA coords z  <->  timbre vector u (128,)
    def u_from_z(self, z):
        return self.mu + (self.comps.T @ (np.asarray(z) * self.sigma))

    def z_from_u(self, u):
        return (self.comps @ (np.asarray(u) - self.mu)) / self.sigma

    def manifold_penalty(self, z, bound=3.0):
        """Soft hinge: 0 inside the stock ellipsoid (|z_k| < bound std), grows outside."""
        over = np.maximum(np.abs(np.asarray(z)) - bound, 0.0)
        return float((over ** 2).sum())


# ------------------------------------------------------------- tensor assembly
def assemble(base_tensor, u):
    """Return a (510,1,256) voice: base prosody kept, base timbre shifted so its
    across-row MEAN becomes `u` (uniform shift preserves per-row structure)."""
    out = base_tensor.clone()
    tim = out[:, :, TIMBRE]                       # (510,1,128)
    tim_mean = tim.mean(dim=0, keepdim=True)      # (1,1,128)
    shift = torch.as_tensor(u, dtype=out.dtype).reshape(1, 1, 128) - tim_mean
    out[:, :, TIMBRE] = tim + shift
    return out.to(torch.float32)


def base_timbre_mean(base_tensor):
    return base_tensor[:, :, TIMBRE].mean(dim=0).reshape(-1).numpy()


# ------------------------------------------------------------------ target cache
def target_embedding(cache="target_emb.npy"):
    if cache and os.path.exists(cache):
        return np.load(cache)
    emb = sim.target_embedding(reference_dir())
    if cache:
        np.save(cache, emb)
    return emb


# ------------------------------------------------------------------------- DSP
def spectral_flatness(wav):
    """Mean spectral flatness — a raspiness / noisiness proxy (higher = noisier).
    Pure DSP (librosa), no pretrained model, so allowed by the rules."""
    import librosa
    sf = librosa.feature.spectral_flatness(y=wav.astype(np.float32) + 1e-9)
    return float(np.mean(sf))


# --------------------------------------------------------------------- fitness
class Fitness:
    """fitness = mean similarity - lam_m*manifold - lam_q*max(0, flatness-base)."""

    def __init__(self, stock, base_tensor, target_emb, texts,
                 lam_m=0.02, lam_q=0.5, dsp=True):
        self.stock = stock
        self.base = base_tensor
        self.target = target_emb
        self.texts = texts
        self.lam_m, self.lam_q, self.dsp = lam_m, lam_q, dsp
        self.n_eval = 0
        # calibrate DSP baseline on the base voice (penalise only deviation above it)
        self.base_flat = 0.0
        if dsp:
            fs = []
            for t in texts:
                w, _ = synth_dur(t, base_tensor)
                fs.append(spectral_flatness(w))
            self.base_flat = float(np.mean(fs))

    def evaluate(self, u, want_audio=False):
        v = assemble(self.base, u)
        sims, flats, durs, wavs = [], [], [], []
        for t in self.texts:
            w, st = synth_dur(t, v)
            sims.append(sim.similarity_to_target(w, self.target))
            durs.append(st)
            if self.dsp:
                flats.append(spectral_flatness(w))
            if want_audio:
                wavs.append(w)
        self.n_eval += 1
        sim_mean = float(np.mean(sims))
        z = self.stock.z_from_u(u)
        pen_m = self.stock.manifold_penalty(z)
        pen_q = max(0.0, float(np.mean(flats)) - self.base_flat) if self.dsp else 0.0
        fit = sim_mean - self.lam_m * pen_m - self.lam_q * pen_q
        info = {"fit": fit, "sim": sim_mean, "pen_m": pen_m, "pen_q": pen_q,
                "frac_min": float(np.mean([d["frac_min"] for d in durs])),
                "fpt": float(np.mean([d["frames_per_tok"] for d in durs])),
                "sims": sims}
        if want_audio:
            info["wavs"] = wavs
        return fit, info


# ------------------------------------------------------------- convex blend util
def convex_blend(voices_dict, names, weights):
    w = np.asarray(weights, dtype=np.float64)
    w = np.clip(w, 0, None)
    w = w / (w.sum() + 1e-12)
    out = None
    for wi, n in zip(w, names):
        term = float(wi) * voices_dict[n]
        out = term if out is None else out + term
    return out.to(torch.float32)
