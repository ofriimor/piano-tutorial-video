"""Realistic piano audio from notes, using the Salamander Grand Piano V3 samples.

Salamander Grand Piano V3 (Yamaha C5) by Alexander Holm, retuned by Markus Fiedler,
SFZ by kinwie (CC-BY 3.0).  The bundled pack keeps 8 of the 16 velocity layers, every
minor third across all 88 keys, and the 88 key-release noises.

What makes it sound like a real piano rather than a "MIDI beep":
  * real recorded strings, 8 velocity layers (tone gets brighter when you play harder),
  * velocity-tracked gain inside each layer, so dynamics are continuous,
  * pitch-shifting at most one semitone with a high-quality resampler (soxr),
  * damper physics: notes keep ringing while the sustain pedal is down, dampers stop the
    string with a fast exponential decay on release, top keys (no dampers) ring freely,
  * re-struck notes are choked softly like a real hammer hitting a vibrating string,
  * key-release noise, quieter the longer the key was held,
  * a stereo concert-hall reverb, slightly richer while the pedal is down (string resonance),
  * soft-knee limiting to keep peaks clean.
"""
from __future__ import annotations

import bisect
import json
import math
import os

import numpy as np

PACK = os.path.join(os.path.dirname(__file__), "assets", "salamander")
SR = 48000
NO_DAMPER_FROM = 90          # F#6 and above have no dampers on a grand piano


class Piano:
    def __init__(self, pack: str = PACK):
        self.pack = pack
        idx = json.load(open(os.path.join(pack, "index.json")))
        self.sr = idx["sample_rate"]
        self.layers: dict[int, list[dict]] = {}
        for n in idx["notes"]:
            self.layers.setdefault(n["center"], []).append(n)
        for c in self.layers:
            self.layers[c].sort(key=lambda n: n["vel"])
        self.centers = sorted(self.layers)
        self.release = {int(k): v for k, v in idx["release"].items()}
        self._raw: dict[str, np.ndarray] = {}
        self._shifted: dict[tuple, np.ndarray] = {}

    # ------------------------------------------------------------------ sample access
    def _load(self, fn):
        if fn not in self._raw:
            import soundfile as sf
            x, sr = sf.read(os.path.join(self.pack, fn), dtype="float32", always_2d=True)
            if x.shape[1] == 1:
                x = np.repeat(x, 2, 1)
            if sr != self.sr:
                import soxr
                x = soxr.resample(x, sr, self.sr).astype(np.float32)
            self._raw[fn] = x
        return self._raw[fn]

    def _voice_sample(self, pitch: int, vel: int):
        c = min(self.centers, key=lambda c: (abs(c - pitch), c))
        layers = self.layers[c]
        reps = [l["vel"] for l in layers]
        bounds = [(a + b) / 2 for a, b in zip(reps, reps[1:])]
        li = bisect.bisect_right(bounds, vel)
        L = layers[li]
        semis = pitch - c + L["tune_cents"] / 100.0
        key = (L["file"], round(semis, 3))
        if key not in self._shifted:
            x = self._load(L["file"])
            if abs(semis) > 1e-4:
                import soxr
                ratio = 2.0 ** (semis / 12.0)
                x = soxr.resample(x, self.sr * ratio, self.sr, quality="VHQ").astype(np.float32)
            self._shifted[key] = x
        # velocity tracking inside the layer: +-~4 dB around the recorded dynamic
        g = (max(vel, 1) / L["vel"]) ** 1.25
        return self._shifted[key], float(np.clip(g, 0.35, 2.2))

    # ------------------------------------------------------------------ render
    def render(self, notes, pedals=None, duration=None, speed=1.0, reverb=0.22,
               progress=None, normalize=True) -> np.ndarray:
        """notes: objects with pitch/start/end/velocity (seconds). Returns (n, 2) float32 @ 48 kHz.

        speed < 1 renders a slower performance at the same pitch (for practice videos)."""
        sr = self.sr
        sp = float(speed)
        sus = sorted((a / sp, b / sp) for a, b in (pedals or {}).get(64, []))
        sus_on = [a for a, _ in sus]
        notes = sorted(notes, key=lambda n: n.start)
        end_t = max([n.end / sp for n in notes] + [b for _, b in sus] + [duration / sp if duration else 0])
        total = int((end_t + 4.0) * sr)
        out = np.zeros((total, 2), np.float32)

        def pedal_release(t):
            """When do the dampers come down for a key released at t?"""
            k = bisect.bisect_right(sus_on, t) - 1
            if k >= 0 and sus[k][1] > t:
                return sus[k][1]
            return t

        # next onset of the same pitch (re-strike choke)
        next_on = [None] * len(notes)
        last_by_pitch = {}
        for i in range(len(notes) - 1, -1, -1):
            p = notes[i].pitch
            next_on[i] = last_by_pitch.get(p)
            last_by_pitch[p] = notes[i].start / sp

        for i, n in enumerate(notes):
            x, g = self._voice_sample(n.pitch, n.velocity)
            t0 = n.start / sp
            key_up = max(n.end / sp, t0 + 0.03)
            damp_at = pedal_release(key_up)
            s0 = int(t0 * sr)
            # damper decay time: long in the bass, short in the treble
            tau = float(np.interp(n.pitch, [21, 48, 72, 89], [0.42, 0.22, 0.12, 0.08]))
            if n.pitch >= NO_DAMPER_FROM:
                damp_at = None
            stop = len(x)
            if damp_at is not None:
                stop = min(stop, int((damp_at - t0 + 6 * tau) * sr))
            choke = None
            if next_on[i] is not None:
                choke = next_on[i] - t0
                stop = min(stop, int((choke + 0.12) * sr))
            stop = max(1, min(stop, total - s0))
            v = x[:stop] * g
            if damp_at is not None or choke is not None:
                t = np.arange(stop, dtype=np.float32) / sr
                env = np.ones(stop, np.float32)
                if damp_at is not None:
                    td = damp_at - t0
                    m = t > td
                    env[m] = np.exp(-(t[m] - td) / tau)
                if choke is not None:
                    m = t > choke
                    env[m] *= np.exp(-(t[m] - choke) / 0.035)
                v = v * env[:, None]
            out[s0:s0 + stop] += v
            # key-release noise (felt + mechanism), quieter the longer the key was held
            rel = self.release.get(n.pitch)
            if rel is not None and n.pitch < NO_DAMPER_FROM:
                held = key_up - t0
                rg = 10 ** ((-37 - 2.0 * held) / 20) * (0.18 + 0.82 * (n.velocity / 127) ** 2) * 6
                r = self._load(rel) * rg
                rs = int(key_up * sr)
                rn = min(len(r), total - rs)
                if rn > 0:
                    out[rs:rs + rn] += r[:rn]
            if progress and i % 200 == 0:
                progress(i / max(1, len(notes)))

        if reverb > 0:
            out = _add_reverb(out, sr, reverb, sus)
        # trim trailing silence, then soft-knee limit to -1 dBFS
        e = np.abs(out).max(1)
        nz = np.where(e > 1e-4)[0]
        if len(nz):
            out = out[:min(len(out), nz[-1] + sr // 2)]
        peak = float(np.percentile(np.abs(out), 99.995)) if len(out) else 1.0
        if peak > 0 and normalize:
            out *= 0.80 / peak
        knee = 0.85
        a = np.abs(out)
        m = a > knee
        out[m] = np.sign(out[m]) * (knee + (1 - knee) * np.tanh((a[m] - knee) / (1 - knee)))
        return out


def _hall_ir(sr, rt60=1.9, seconds=2.6, seed=3):
    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    t = np.arange(n) / sr
    decay = np.exp(-6.91 * t / rt60)
    ir = rng.standard_normal((n, 2)).astype(np.float32) * decay[:, None]
    # darker tail: progressively low-pass with a one-pole filter whose cutoff falls over time
    out = np.empty_like(ir)
    y = np.zeros(2, np.float32)
    a = np.clip(0.25 + 0.7 * (t / seconds), 0, 0.95).astype(np.float32)
    for i in range(0, n, 256):          # block-wise coefficient update (fast enough, done once)
        ai = a[i]
        blk = ir[i:i + 256]
        for j in range(len(blk)):
            y = ai * y + (1 - ai) * blk[j]
            out[i + j] = y
    pre = int(0.014 * sr)
    out = np.concatenate([np.zeros((pre, 2), np.float32), out])
    # early reflections
    for d, gl, gr in ((0.019, 0.5, 0.35), (0.027, 0.3, 0.45), (0.041, 0.25, 0.2), (0.053, 0.18, 0.22)):
        k = int(d * sr)
        out[k, 0] += gl
        out[k, 1] += gr
    out /= np.sqrt((out ** 2).sum(0, keepdims=True)) + 1e-9
    return out


_IR = {}


def _add_reverb(x, sr, wet, sus):
    if sr not in _IR:
        cache = os.path.join(os.path.expanduser("~"), ".cache", "piano_tutor", f"hall_{sr}.npy")
        if os.path.exists(cache):
            _IR[sr] = np.load(cache)
        else:
            _IR[sr] = _hall_ir(sr)
            try:
                os.makedirs(os.path.dirname(cache), exist_ok=True)
                np.save(cache, _IR[sr])
            except OSError:
                pass
    ir = _IR[sr]
    # pedal down -> a touch more resonance (sympathetic strings)
    send = np.full(len(x), wet, np.float32)
    for a, b in sus:
        send[int(a * sr):int(b * sr)] = wet * 1.35
    k = int(0.05 * sr)
    send = np.convolve(send, np.ones(k, np.float32) / k, mode="same")
    dry = x
    wetsig = x * send[:, None]
    n = len(x) + len(ir) - 1
    nfft = 1 << (n - 1).bit_length()
    y = np.empty((n, 2), np.float32)
    for c in range(2):
        Y = np.fft.rfft(wetsig[:, c], nfft) * np.fft.rfft(ir[:, c], nfft)
        y[:, c] = np.fft.irfft(Y, nfft)[:n]
    y[:len(dry)] += dry * (1 - 0.5 * wet)
    return y


def render_to_wav(notes, pedals, path, duration=None, speed=1.0, progress=None) -> str:
    import soundfile as sf
    audio = Piano().render(notes, pedals, duration=duration, speed=speed, progress=progress)
    sf.write(path, audio, SR, subtype="PCM_24")
    return path
