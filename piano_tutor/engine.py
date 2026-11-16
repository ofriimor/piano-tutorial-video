"""Fast, torch-free transkun inference.

The transkun v2 network (Yan & Duan, MIT licence) was exported once to ONNX/OpenVINO
(`tools/export_transkun.py`).  At run time:

    audio -> numpy mel front end -> OpenVINO (transformer + interval scorer)
          -> numpy semi-CRF Viterbi -> numpy velocity / onset-offset refinement heads

This gives the same notes as the original PyTorch model, needs no 3 GB torch/CUDA install,
and runs about 1.6x faster on CPU (about 3x with ``precision="bf16"`` on CPUs with AMX).
"""
from __future__ import annotations

import math
import os
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

MODEL_DIR = os.path.join(os.path.dirname(__file__), "assets", "transkun")
FS = 44100
HOP = 1024
WIN = 4096
SEG_SECONDS = 16.0
HOP_SECONDS = 8.0
TARGETS = [-64, -67] + list(range(21, 109))      # sustain, soft pedal, 88 keys


@dataclass
class Event:
    start: float
    end: float
    pitch: int
    velocity: int
    has_onset: bool = True
    has_offset: bool = True


# --------------------------------------------------------------------------- front end
class _FrontEnd:
    def __init__(self):
        d = np.load(os.path.join(MODEL_DIR, "frontend.npz"))
        self.wins = d["wins"].astype(np.float32)            # (6, 4096)
        self.mel = d["mel"].astype(np.float32)              # (2049, 229)
        self.eps = float(d["eps"])

    def __call__(self, seg: np.ndarray) -> np.ndarray:
        """seg: (2, n) float32 -> features (1, T, 229, 6), exactly as transkun computes them."""
        n = seg.shape[-1]
        n_frame = math.ceil(n / HOP) + 1
        lpad = WIN // 2
        rpad = (n_frame - 1) * HOP + WIN // 2 - n
        x = np.pad(seg, ((0, 0), (lpad, rpad)))
        frames = np.lib.stride_tricks.sliding_window_view(x, WIN, axis=-1)[:, ::HOP]
        frames = frames[:, :n_frame]
        mu = frames.mean(dtype=np.float64)
        sd = frames.std(ddof=1, dtype=np.float64)
        spec = np.zeros((n_frame, WIN // 2 + 1, len(self.wins)), np.float32)
        for c in range(frames.shape[0]):                     # stereo -> power, averaged (mono)
            f = ((frames[c] - mu) / (sd + 1e-8)).astype(np.float32)
            for w in range(len(self.wins)):
                X = np.fft.rfft(f * self.wins[w], axis=-1) / math.sqrt(WIN)
                spec[:, :, w] += (X.real ** 2 + X.imag ** 2).astype(np.float32)
        spec *= 1.0 / frames.shape[0]
        mel = np.einsum("tfw,fm->tmw", spec, self.mel, optimize=True)
        eps = self.eps
        mel = (np.log(mel + eps) - math.log(eps)) / (-math.log(eps))
        return mel[None].astype(np.float32)


# --------------------------------------------------------------------------- CRF decode
def viterbi_backward(score: np.ndarray, noise: np.ndarray, forced_start=None):
    """Port of transkun.CRF.viterbiBackward. score (T, T, B), noise (T-1, B)."""
    T, _, B = score.shape
    q = np.zeros((T, B), np.float32)
    scoreT = np.ascontiguousarray(score.transpose(1, 0, 2))
    diag = np.ascontiguousarray(np.diagonal(score, axis1=0, axis2=1).T)   # (T, B)
    diag_pos = diag > 0
    q[T - 1] = diag[T - 1] * diag_pos[T - 1]
    ptr = np.empty((T - 1, B), np.int32)
    for i in range(1, T):
        sub = scoreT[T - i - 1, T - i:, :]
        skip = q[T - i] + noise[T - i - 1]
        cand = q[T - i:] + sub
        best = cand.argmax(0)
        bestv = cand[best, np.arange(B)]
        take = bestv > skip                      # torch.max picks the first max on ties
        cur = np.where(take, bestv, skip)
        ptr[i - 1] = np.where(take, best, -1)
        q[T - i - 1] = cur + diag[T - i - 1] * diag_pos[T - i - 1]
    if forced_start is None:
        forced_start = [0] * B
    result = []
    for idx in range(B):
        j = forced_start[idx]
        cur = []
        col = ptr[:, idx]
        dcol = diag_pos[:, idx]
        while j < T - 1:
            sel = int(col[T - j - 2])
            if dcol[j]:
                cur.append((j, j))
            if sel < 0:
                j += 1
            else:
                i = sel + j + 1
                cur.append((j, i))
                j = i
        if score[T - 1, T - 1, idx] > 0:
            cur.append((T - 1, T - 1))
        result.append(cur)
    return result


# --------------------------------------------------------------------------- heads
def _erf(x):
    # Abramowitz & Stegun 7.1.26 (|err| < 1.5e-7)
    s = np.sign(x)
    a = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * a)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
               + 0.254829592) * t * np.exp(-a * a)
    return s * y


def _gelu(x):
    return 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0)))


def _cb_mean(logits):
    """Mean of torch.distributions.ContinuousBernoulli(logits=...)."""
    p = 1.0 / (1.0 + np.exp(-logits))
    p = np.clip(p, 1e-6, 1 - 1e-6)
    out = np.empty_like(p)
    near = np.abs(p - 0.5) < 1e-3
    pf = p[~near]
    out[~near] = pf / (2 * pf - 1) + 1.0 / (2 * np.arctanh(1 - 2 * pf))
    x = p[near] - 0.5
    out[near] = 0.5 + x / 3.0 + 16.0 / 45.0 * x ** 3
    return out


class _Heads:
    def __init__(self):
        d = np.load(os.path.join(MODEL_DIR, "heads.npz"))
        self.w = {k: d[k].astype(np.float32) for k in d.files}

    def __call__(self, feats):
        w = self.w
        hv = _gelu(feats @ w["vel_w1"].T + w["vel_b1"])
        vel = (hv @ w["vel_w2"].T + w["vel_b2"]).argmax(-1)
        ho = _gelu(feats @ w["of_w1"].T + w["of_b1"])
        of = ho @ w["of_w2"].T + w["of_b2"]
        of_val = np.clip((_cb_mean(of[:, :2]) - 0.5) / 0.99, -0.5, 0.5)
        of_pres = of[:, 2:] > 0
        return vel, of_val, of_pres


# --------------------------------------------------------------------------- network
class _Net:
    def __init__(self, precision="f32", threads=0):
        import openvino as ov
        core = ov.Core()
        xml = os.path.join(MODEL_DIR, "transkun_v2.xml")
        cfg = {"INFERENCE_PRECISION_HINT": precision, "PERFORMANCE_HINT": "LATENCY"}
        if threads:
            cfg["INFERENCE_NUM_THREADS"] = int(threads)
        cache = os.path.join(os.path.expanduser("~"), ".cache", "piano_tutor", "ov")
        try:
            os.makedirs(cache, exist_ok=True)
            core.set_property({"CACHE_DIR": cache})
        except Exception:
            pass
        self.compiled = core.compile_model(core.read_model(xml), "CPU", cfg)
        self.req = self.compiled.create_infer_request()

    def __call__(self, feat):
        out = self.req.infer({0: feat})
        S, Sk, ctx = (out[o] for o in self.compiled.outputs)
        return S, Sk, ctx


class Transkun:
    def __init__(self, precision="f32", threads=0):
        self.front = _FrontEnd()
        self.heads = _Heads()
        self.net = _Net(precision, threads)

    # -- one 16 s window -------------------------------------------------------------
    def _segment(self, feat, start_pos, last_frame_idx):
        S, Sk, ctx = self.net(feat)
        n_sym = len(TARGETS)
        path = viterbi_backward(S, Sk, start_pos)
        ctx = ctx[0]                                          # (sym, T, D)
        flat = [(s, a, b) for s, ivs in enumerate(path) for (a, b) in ivs]
        if not flat:
            return [], [0] * n_sym
        sy = np.array([f[0] for f in flat])
        ia = np.array([f[1] for f in flat])
        ib = np.array([f[2] for f in flat])
        ca, cb = ctx[sy, ia], ctx[sy, ib]
        vel, of_val, of_pres = self.heads(np.concatenate([ca, cb, ca * cb], -1))
        frame_dur = HOP / FS
        events, last_p, n = [], [], 0
        for j, pitch in enumerate(TARGETS):
            last_end, cur_last = 0.0, 0
            for (a, b) in path[j]:
                start = (a + of_val[n, 0]) * frame_dur
                end = (b + of_val[n, 1]) * frame_dur
                has_on = (a > 0) or bool(of_pres[n, 0])
                has_off = (b < last_frame_idx) or bool(of_pres[n, 1])
                start = max(start, last_end)
                end = max(end, start + 1e-8)
                last_end = end
                events.append(Event(start, end, pitch, int(vel[n]), has_on, has_off))
                if has_off:
                    cur_last = b
                n += 1
            last_p.append(cur_last)
        events.sort(key=lambda e: (e.start, e.end, e.pitch))
        return events, last_p

    # -- whole recording (mirrors transkun's TransKun.transcribe) ----------------------
    def transcribe(self, audio: np.ndarray, progress=None):
        """audio: (n, 2) float32 at 44.1 kHz -> list[Event] (negative pitch = pedal)."""
        x = audio.T.astype(np.float32)
        pad = SEG_SECONDS - HOP_SECONDS
        lp = math.ceil(pad * FS)
        x = np.pad(x, ((0, 0), (lp, lp)))
        n_sample = x.shape[-1]
        real_end = n_sample - lp
        step = math.ceil(HOP_SECONDS * FS / HOP) * HOP
        seg_size = math.ceil(SEG_SECONDS * FS)
        start_pos = [math.floor(pad * FS / HOP)] * len(TARGETS)
        last_frame_idx = round(seg_size / HOP)
        by_type = defaultdict(list)
        starts = [i for i in range(0, n_sample, step) if i < real_end]   # skip all-padding windows

        def features(i):
            seg = x[:, i:min(i + seg_size, n_sample)]
            if seg.shape[-1] < seg_size:
                seg = np.pad(seg, ((0, 0), (0, seg_size - seg.shape[-1])))
            return self.front(seg)

        from concurrent.futures import ThreadPoolExecutor
        pool = ThreadPoolExecutor(1)                 # front end of window k+1 overlaps the net on k
        nxt = pool.submit(features, starts[0]) if starts else None
        for k, i in enumerate(starts):
            begin = i / FS - pad
            feat = nxt.result()
            nxt = pool.submit(features, starts[k + 1]) if k + 1 < len(starts) else None
            evs, last_p = self._segment(feat, start_pos, last_frame_idx)
            start_pos = [max(p - int(step / HOP), 0) for p in last_p]
            for e in evs:
                e.start = max(e.start + begin, 0.0)
                e.end = max(e.end + begin, e.start)
            for e in evs:
                lst = by_type[e.pitch]
                if lst and e.start < lst[-1].end:
                    if e.has_onset:
                        lst[-1] = e
                    else:
                        lst[-1].has_offset = e.has_offset
                        lst[-1].end = max(e.end, lst[-1].end)
                    continue
                if e.has_onset:
                    lst.append(e)
            if progress:
                progress((k + 1) / len(starts))
        pool.shutdown()
        for lst in by_type.values():
            if lst:
                lst[-1].has_offset = True
        events = [e for lst in by_type.values() for e in lst if e.has_offset]
        events.sort(key=lambda e: (e.start, e.end, e.pitch))
        last = {}
        out = []
        for e in events:                         # resolveOverlapping
            if e.pitch in last and out[last[e.pitch]].end > e.start:
                out[last[e.pitch]].end = e.start
            last[e.pitch] = len(out)
            out.append(e)
        out.sort(key=lambda e: (e.start, e.end, e.pitch))
        return out


_MODEL = {}


def get_model(precision="f32", threads=0) -> Transkun:
    key = (precision, threads)
    if key not in _MODEL:
        _MODEL[key] = Transkun(precision, threads)
    return _MODEL[key]
