---
name: piano-tutorial-video
description: Turn a piano recording (audio or video) into a falling-notes tutorial video showing every key, hand, note length and the sustain pedal, plus a MIDI.
---

# Piano tutorial video from a recording

The person gives you a piano recording (mp3, wav, m4a, flac, mp4, mov, webm…) or a MIDI file.
You give back:
- an MP4 falling-notes video, Synthesia style, with the original audio in sync,
- a two-track MIDI file (Right Hand / Left Hand, plus pedal).

The video shows every note's pitch, onset, length, velocity (as brightness), the hand that plays
it and the sustain pedal. Transcription uses **transkun**, a state-of-the-art piano transcriber
with pedal detection. Its weights ship inside the pip package, so it works offline once installed.

## Workflow

1. **Get the input.** Use the attached file. If the person only gives a YouTube or other link,
   ask them to upload the file instead. The workspace usually can't download from those sites.
2. **Set up** (first time in a session; takes about 2 minutes):
   ```bash
   pip install --break-system-packages -q torch transkun moduleconf soxr pretty_midi mido opencv-python pillow numpy
   which ffmpeg
   ```
   - Install torch from **PyPI**. download.pytorch.org is often blocked. The PyPI wheel is large but works on CPU.
   - Don't try to fetch other model checkpoints (zenodo, huggingface). They are usually blocked,
     and transkun already has its weights.
3. **Write the code.** Create every file in the *Source* section below, exactly as written, under
   a folder `piano_tutor_tool/` in the working directory. Also create an empty `piano_tutor/__init__.py`.
4. **Run it:**
   ```bash
   cd piano_tutor_tool && python3 make_video.py "<input>" -o out --title "<Song title>"
   ```
   - On 2 CPU cores, transcription runs at about real time, and rendering 1080p60 at about 1 s per second of music.
     For songs longer than about 4 minutes, run it in the background with a long timeout, or render at
     `--resolution 1280x720 --fps 30` first.
   - Options:
     - `--speed 0.5`: practice version; the audio is time-stretched without changing pitch.
     - `--labels none|name|octave`
     - `--flats`
     - `--range auto`: zoom the keyboard to the notes used.
     - `--theme classic|neon|warm`
     - `--split 60`: fixed hand split at middle C.
     - `--lookahead 2.6`: seconds of upcoming notes visible on screen.
     - `--resolution`, `--fps`
     - `--device cuda`
     - `--engine basicpitch`: weaker fallback, no pedal.
5. **Check before delivering.** Grab 2–3 frames and look at them with Read:
   `ffmpeg -v error -ss 10 -i out/<video>.mp4 -frames:v 1 f10.png`.
   Confirm that:
   - bars land on the right keys,
   - pressed keys light up in the hand colour,
   - labels fit on the bars,
   - the PEDAL pill appears when the recording uses the pedal.

   Also check the reported note count. Near zero means the input has no audible piano. A huge
   count on a simple piece suggests other instruments or vocals are present.
6. **Deliver** the MP4 and the MIDI with SendUserFile. Give a one-line summary (notes detected,
   pedal presses), and offer a half-speed practice version and theme/label changes.

## What to tell the person (honestly)

- Accuracy is very high on clean **solo piano**. Vocals, other instruments, heavy reverb or
  low-quality audio add wrong or missing notes.
- Hand assignment is inferred, because audio doesn't show which hand plays a note. `--split` overrides it.
- No fingering is shown.
- For hand corrections, they can edit the MIDI in MuseScore and send it back. Then run
  `make_video.py fixed.mid`. A MIDI input skips transcription and renders a silent video.

## Changing the look

All visuals are in `render.py`:
- `THEMES`: colours per hand, white and black keys, background gradient.
- `RenderOptions`: defaults.
- `_draw_keyboard`: keyboard drawing.
- The main frame loop: note bars, then keyboard and pressed keys, then glow and particles, then the HUD.

If the person wants it to match a specific reference video, ask what differs (colours, labels on
keys vs bars, keyboard style), change `render.py`, and re-check frames.

## Source

### `piano_tutor/transcribe.py`

```python
"""Audio loading + piano transcription.

Engines
-------
transkun   (default) Transformer + semi-CRF piano transcriber (Yan & Duan, 2024).
           State of the art on MAESTRO; gives onset, offset, velocity AND sustain/
           sostenuto/soft pedal.  Weights ship inside the pip package.
basicpitch (fallback) Spotify Basic Pitch.  Lighter, less accurate on piano, no pedal.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Note:
    pitch: int          # MIDI number, 21 (A0) .. 108 (C8)
    start: float        # seconds
    end: float          # seconds
    velocity: int       # 1..127
    hand: str = "R"     # "L" or "R" (filled in by hands.assign_hands)


@dataclass
class Transcription:
    notes: list[Note]
    pedals: dict[int, list[tuple[float, float]]] = field(default_factory=dict)  # cc -> [(on, off)]
    duration: float = 0.0


# ----------------------------------------------------------------------------- audio
def load_audio(path: str, sr: int = 44100, channels: int = 2) -> np.ndarray:
    """Decode any audio OR video file with ffmpeg -> float32 array (frames, channels)."""
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", str(channels),
           "-ar", str(sr), "-f", "f32le", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    audio = np.frombuffer(raw, dtype=np.float32).reshape(-1, channels)
    if audio.size == 0:
        raise ValueError(f"No audio stream found in {path}")
    return audio.copy()


def extract_audio_file(path: str, out_wav: str, start: float = 0.0, end: float | None = None,
                       speed: float = 1.0) -> str:
    """Write the (optionally trimmed / tempo-changed) soundtrack used in the final video."""
    cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.3f}"]
    if end is not None:
        cmd += ["-to", f"{end:.3f}"]
    cmd += ["-i", path, "-vn", "-ac", "2", "-ar", "44100"]
    if abs(speed - 1.0) > 1e-6:
        cmd += ["-af", _atempo_chain(speed)]
    cmd += [out_wav]
    subprocess.run(cmd, check=True)
    return out_wav


def _atempo_chain(speed: float) -> str:
    parts, s = [], speed
    while s < 0.5:
        parts.append("atempo=0.5"); s /= 0.5
    while s > 2.0:
        parts.append("atempo=2.0"); s /= 2.0
    parts.append(f"atempo={s:.5f}")
    return ",".join(parts)


# ----------------------------------------------------------------------------- engines
_TRANSKUN_MODEL = None


def _transkun_model(device: str):
    global _TRANSKUN_MODEL
    if _TRANSKUN_MODEL is None:
        import importlib.resources as ir
        import moduleconf
        import torch

        base = ir.files("transkun") / "pretrained"
        conf_mgr = moduleconf.parseFromFile(str(base / "2.0.conf"))
        TransKun = conf_mgr["Model"].module.TransKun
        conf = conf_mgr["Model"].config
        ckpt = torch.load(str(base / "2.0.pt"), map_location=device, weights_only=False)
        model = TransKun(conf=conf).to(device)
        state = ckpt.get("best_state_dict", ckpt.get("state_dict"))
        model.load_state_dict(state, strict=False)
        model.eval()
        _TRANSKUN_MODEL = model
    return _TRANSKUN_MODEL


def _transcribe_transkun(audio_path: str, device: str, progress=None) -> Transcription:
    import torch
    torch.set_grad_enabled(False)
    try:
        torch.set_num_threads(max(1, os.cpu_count() or 1))
    except Exception:
        pass
    model = _transkun_model(device)
    audio = load_audio(audio_path, sr=model.fs, channels=2)
    if progress:
        progress(0.15, "Listening to every note (transkun)...")
    x = torch.from_numpy(audio).to(device)
    est = model.transcribe(x, discardSecondHalf=False)

    notes, pedals = [], {}
    for n in est:
        if n.pitch > 0:
            if 21 <= n.pitch <= 108 and n.end > n.start:
                notes.append(Note(int(n.pitch), float(n.start), float(n.end),
                                  int(np.clip(n.velocity, 1, 127))))
        else:  # negative pitch encodes a pedal control change number
            pedals.setdefault(-int(n.pitch), []).append((float(n.start), float(n.end)))
    for k in pedals:
        pedals[k].sort()
    return Transcription(notes, pedals, duration=len(audio) / model.fs)


def _transcribe_basicpitch(audio_path: str, progress=None) -> Transcription:
    from basic_pitch import ICASSP_2022_MODEL_PATH
    from basic_pitch.inference import predict

    with tempfile.TemporaryDirectory() as td:
        wav = os.path.join(td, "in.wav")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", audio_path, "-vn", "-ac", "1",
                        "-ar", "22050", wav], check=True)
        onnx = str(ICASSP_2022_MODEL_PATH).rstrip("/")
        if not onnx.endswith(".onnx"):
            onnx = os.path.join(os.path.dirname(onnx), "nmp.onnx")
        _, midi, _ = predict(wav, onnx, onset_threshold=0.5, frame_threshold=0.3,
                             minimum_note_length=58, minimum_frequency=27.5,
                             maximum_frequency=4186.0, melodia_trick=True)
        dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                                    "format=duration", "-of", "csv=p=0", wav],
                                   capture_output=True, text=True).stdout or 0)
    notes = [Note(n.pitch, n.start, n.end, n.velocity)
             for inst in midi.instruments for n in inst.notes if 21 <= n.pitch <= 108]
    return Transcription(notes, {}, duration=dur)


def read_midi(path: str) -> Transcription:
    """Use an existing MIDI file instead of audio (skips transcription)."""
    import pretty_midi
    pm = pretty_midi.PrettyMIDI(path)
    notes, pedals = [], {}
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        notes += [Note(n.pitch, n.start, n.end, n.velocity) for n in inst.notes
                  if 21 <= n.pitch <= 108]
        for cc_num in (64, 66, 67):
            on = None
            for cc in sorted((c for c in inst.control_changes if c.number == cc_num),
                             key=lambda c: c.time):
                if cc.value >= 64 and on is None:
                    on = cc.time
                elif cc.value < 64 and on is not None:
                    pedals.setdefault(cc_num, []).append((on, cc.time)); on = None
            if on is not None:
                pedals.setdefault(cc_num, []).append((on, pm.get_end_time()))
    return Transcription(notes, pedals, duration=pm.get_end_time())


def transcribe(path: str, engine: str = "transkun", device: str = "cpu",
               progress=None) -> Transcription:
    if path.lower().endswith((".mid", ".midi")):
        tr = read_midi(path)
    elif engine == "transkun":
        tr = _transcribe_transkun(path, device, progress)
    elif engine == "basicpitch":
        tr = _transcribe_basicpitch(path, progress)
    else:
        raise ValueError(f"unknown engine {engine}")
    tr.notes.sort(key=lambda n: (n.start, n.pitch))
    tr.notes = _merge_overlaps(tr.notes)
    return tr


def _merge_overlaps(notes: list[Note]) -> list[Note]:
    """Same key can't be held twice: trim a note when the same pitch is struck again."""
    last: dict[int, Note] = {}
    out = []
    for n in notes:
        prev = last.get(n.pitch)
        if prev is not None and prev.end > n.start:
            prev.end = max(prev.start + 0.02, n.start - 0.005)
        last[n.pitch] = n
        out.append(n)
    return out


def write_midi(tr: Transcription, path: str, speed: float = 1.0) -> str:
    """Two-track MIDI (Right hand / Left hand) + pedals. Opens in Synthesia, MuseScore, DAWs."""
    import pretty_midi
    pm = pretty_midi.PrettyMIDI(resolution=960)
    tracks = {}
    for hand, name in (("R", "Right Hand"), ("L", "Left Hand")):
        tracks[hand] = pretty_midi.Instrument(program=0, name=name)
        pm.instruments.append(tracks[hand])
    for n in tr.notes:
        tracks[n.hand].notes.append(pretty_midi.Note(n.velocity, n.pitch, n.start / speed,
                                                     n.end / speed))
    for cc_num, spans in tr.pedals.items():
        for on, off in spans:
            for inst in tracks.values():
                inst.control_changes.append(pretty_midi.ControlChange(cc_num, 127, on / speed))
                inst.control_changes.append(pretty_midi.ControlChange(cc_num, 0, off / speed))
    pm.write(path)
    return path
```

### `piano_tutor/hands.py`

```python
"""Left/right hand separation.

A transcription only tells us *which keys*, not *which hand*.  We split with a
dynamic-programming tracker: notes struck together form a chord; for every chord
we try every split point (everything below -> left hand, above -> right hand) and
pick the one minimising
    * distance of each hand's notes to that hand's recent position,
    * span of each hand (a hand can't stretch beyond ~a 10th),
    * hand crossing / both hands on the same note region.
Hand positions then glide toward the notes they just played.
"""
from __future__ import annotations

from .transcribe import Note

CHORD_WINDOW = 0.035   # notes within 35 ms are "together"
MAX_SPAN = 16          # semitones a hand can comfortably cover


def _group_chords(notes: list[Note]) -> list[list[Note]]:
    groups, cur = [], []
    for n in sorted(notes, key=lambda n: (n.start, n.pitch)):
        if cur and n.start - cur[0].start > CHORD_WINDOW:
            groups.append(cur); cur = []
        cur.append(n)
    if cur:
        groups.append(cur)
    return groups


def assign_hands(notes: list[Note], split: int | None = None) -> None:
    """Fill note.hand in place.  If `split` is given, use a fixed split pitch instead."""
    if not notes:
        return
    if split is not None:
        for n in notes:
            n.hand = "L" if n.pitch < split else "R"
        return

    pitches = sorted(n.pitch for n in notes)
    lo = pitches[len(pitches) // 10]
    hi = pitches[(len(pitches) * 9) // 10]
    left_c, right_c = float(min(lo, 55)), float(max(hi, 67))
    if right_c - left_c < 8:
        left_c, right_c = left_c - 6, right_c + 6

    # notes still sounding per hand (for span checks against held keys)
    held = {"L": [], "R": []}
    for chord in _group_chords(notes):
        t = chord[0].start
        for h in held:
            held[h] = [n for n in held[h] if n.end > t + 0.05]
        chord.sort(key=lambda n: n.pitch)
        best, best_cost = 0, float("inf")
        for k in range(len(chord) + 1):          # chord[:k] -> L, chord[k:] -> R
            L = [n.pitch for n in chord[:k]] + [n.pitch for n in held["L"]]
            R = [n.pitch for n in chord[k:]] + [n.pitch for n in held["R"]]
            cost = 0.0
            for n in chord[:k]:
                cost += abs(n.pitch - left_c)
            for n in chord[k:]:
                cost += abs(n.pitch - right_c)
            for grp in (L, R):
                if grp:
                    span = max(grp) - min(grp)
                    if span > MAX_SPAN:
                        cost += 40 * (span - MAX_SPAN)
            if L and R and max(L) >= min(R):   # crossing
                cost += 25
            # each hand plays at most 5 fingers
            if len(L) > 5: cost += 30 * (len(L) - 5)
            if len(R) > 5: cost += 30 * (len(R) - 5)
            if cost < best_cost:
                best, best_cost = k, cost
        for i, n in enumerate(chord):
            n.hand = "L" if i < best else "R"
        Lp = [n.pitch for n in chord[:best]]
        Rp = [n.pitch for n in chord[best:]]
        if Lp:
            left_c = 0.5 * left_c + 0.5 * (sum(Lp) / len(Lp))
            held["L"] += chord[:best]
        if Rp:
            right_c = 0.5 * right_c + 0.5 * (sum(Rp) / len(Rp))
            held["R"] += chord[best:]
        # keep hand centres apart
        if right_c - left_c < 5:
            mid = (right_c + left_c) / 2
            left_c, right_c = mid - 2.5, mid + 2.5
```

### `piano_tutor/render.py`

```python
"""Falling-notes ("Synthesia style") piano tutorial video renderer.

Draws with OpenCV/numpy and streams raw frames into ffmpeg (H.264 + AAC),
so a 1080p60 video renders at well above real time on a laptop CPU.
"""
from __future__ import annotations

import bisect
import math
import os
import subprocess
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .transcribe import Transcription, _atempo_chain

NAMES_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
NAMES_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
BLACK = {1, 3, 6, 8, 10}
BLACK_OFFSET = {1: -0.10, 3: 0.10, 6: -0.13, 8: 0.0, 10: 0.13}  # fraction of white width


def _hex(h: str) -> tuple[int, int, int]:          # "#rrggbb" -> BGR
    h = h.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


THEMES = {
    # name: (right-hand white, right black, left white, left black, bg top, bg bottom)
    "classic": ("#7CE38B", "#3FAE55", "#5BB4FF", "#2F7FD6", "#0B0E16", "#161B29"),
    "neon":    ("#FF5FA2", "#C9306F", "#36E0E0", "#1A9E9E", "#08060F", "#16102A"),
    "warm":    ("#FFB547", "#D9831A", "#B58CFF", "#7E55D9", "#0F0C0A", "#201A15"),
}


@dataclass
class RenderOptions:
    width: int = 1920
    height: int = 1080
    fps: int = 60
    lookahead: float = 2.6          # seconds of music visible above the keyboard
    speed: float = 1.0              # 0.5 = half-speed practice video
    theme: str = "classic"
    labels: str = "name"            # none | name | octave
    flats: bool = False
    key_range: str = "full"         # full (88 keys) | auto (zoom to the notes used)
    title: str = ""
    crf: int = 18
    preset: str = "veryfast"
    particles: bool = True


def _font(size: int, bold: bool = True):
    for p in ("/usr/share/fonts/opentype/inter/Inter-Bold.otf" if bold else
              "/usr/share/fonts/opentype/inter/Inter-Medium.otf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
              "C:/Windows/Fonts/arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _text_sprite(text: str, size: int, color=(255, 255, 255), bold=True):
    """Pre-render text -> (bgr float32, alpha float32) for fast blending."""
    font = _font(size, bold)
    l, t, r, b = font.getbbox(text)
    w, h = max(1, r - l + 2), max(1, b - t + 2)
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(im).text((1 - l, 1 - t), text, font=font, fill=tuple(color) + (255,))
    a = np.asarray(im).astype(np.float32)
    bgr = a[:, :, 2::-1].copy()
    alpha = a[:, :, 3:4] / 255.0
    return bgr, alpha


def _blit(frame, sprite, x, y, opacity=1.0):
    bgr, alpha = sprite
    h, w = alpha.shape[:2]
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x0 >= x1 or y0 >= y1:
        return
    sb = bgr[y0 - y:y1 - y, x0 - x:x1 - x]
    sa = alpha[y0 - y:y1 - y, x0 - x:x1 - x] * opacity
    roi = frame[y0:y1, x0:x1].astype(np.float32)
    frame[y0:y1, x0:x1] = (roi * (1 - sa) + sb * sa).astype(np.uint8)


def _add(frame, sprite, x, y, gain=1.0):
    """Additive blend of a float32 glow sprite."""
    h, w = sprite.shape[:2]
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x0 >= x1 or y0 >= y1:
        return
    s = sprite[y0 - y:y1 - y, x0 - x:x1 - x] * gain
    roi = frame[y0:y1, x0:x1].astype(np.float32) + s
    frame[y0:y1, x0:x1] = np.minimum(roi, 255).astype(np.uint8)


def _round_rect(img, x0, y0, x1, y1, r, color):
    x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
    if x1 <= x0 or y1 <= y0:
        return
    r = int(max(0, min(r, (x1 - x0) // 2, (y1 - y0) // 2)))
    if r == 0:
        cv2.rectangle(img, (x0, y0), (x1, y1), color, -1)
        return
    cv2.rectangle(img, (x0 + r, y0), (x1 - r, y1), color, -1)
    cv2.rectangle(img, (x0, y0 + r), (x1, y1 - r), color, -1)
    for cx, cy in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
        cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)


def _shade(c, f):
    return tuple(int(np.clip(v * f, 0, 255)) for v in c)


def _mix(c, d, t):
    return tuple(int(a * (1 - t) + b * t) for a, b in zip(c, d))


class Keyboard:
    def __init__(self, lo: int, hi: int, width: int, x_off: int, y: int, height: int):
        self.lo, self.hi = lo, hi
        whites = [p for p in range(lo, hi + 1) if p % 12 not in BLACK]
        self.ww = width / len(whites)
        self.bw = self.ww * 0.58
        self.y, self.h = y, height
        self.bh = int(height * 0.64)
        self.x = {}      # pitch -> (x0, x1)
        wi = 0
        for p in range(lo, hi + 1):
            if p % 12 not in BLACK:
                self.x[p] = (x_off + wi * self.ww, x_off + (wi + 1) * self.ww)
                wi += 1
        for p in range(lo, hi + 1):
            if p % 12 in BLACK:
                edge = self.x[p - 1][1] if p - 1 in self.x else x_off
                c = edge + BLACK_OFFSET[p % 12] * self.ww
                self.x[p] = (c - self.bw / 2, c + self.bw / 2)

    @staticmethod
    def is_black(p):
        return p % 12 in BLACK


def _key_range(tr: Transcription, mode: str):
    if mode == "full" or not tr.notes:
        return 21, 108
    lo = min(n.pitch for n in tr.notes)
    hi = max(n.pitch for n in tr.notes)
    lo = max(21, (lo // 12) * 12 - 0)              # start on a C
    hi = min(108, (hi // 12) * 12 + 11 + 1)        # end on the next C
    if hi - lo < 36:                               # at least 3 octaves
        pad = (36 - (hi - lo)) // 24 * 12 + 12
        lo, hi = max(21, lo - pad // 2 // 12 * 12), min(108, hi + pad // 2)
    while lo % 12 in BLACK:
        lo -= 1
    while hi % 12 in BLACK:
        hi += 1
    return lo, hi


def render_video(tr: Transcription, audio_path: str | None, out_path: str,
                 opt: RenderOptions = RenderOptions(), progress=None) -> str:
    W, H, fps = opt.width, opt.height, opt.fps
    S = H / 1080.0                                   # global scale factor
    theme = THEMES.get(opt.theme, THEMES["classic"])
    col = {("R", False): _hex(theme[0]), ("R", True): _hex(theme[1]),
           ("L", False): _hex(theme[2]), ("L", True): _hex(theme[3])}
    names = NAMES_FLAT if opt.flats else NAMES_SHARP

    # ---------------------------------------------------------------- timing
    sp = opt.speed
    notes = sorted(tr.notes, key=lambda n: n.start)
    first = notes[0].start / sp if notes else 0.0
    last = max((n.end for n in notes), default=tr.duration) / sp
    lead = max(0.0, opt.lookahead + 1.0 - first)   # silence before music so notes can fall in
    total = lead + max(last, tr.duration / sp) + 1.5
    n_frames = int(math.ceil(total * fps))

    starts = np.array([n.start / sp + lead for n in notes])
    ends = np.array([n.end / sp + lead for n in notes])
    pitches = [n.pitch for n in notes]
    hands = [n.hand for n in notes]
    vels = [n.velocity for n in notes]
    max_dur = float((ends - starts).max()) if len(notes) else 0.0
    sustain = [(a / sp + lead, b / sp + lead) for a, b in tr.pedals.get(64, [])]
    sus_starts = [a for a, _ in sustain]

    # ---------------------------------------------------------------- layout
    kb_h = int(round(H * 0.17))
    felt_h = max(3, int(5 * S))
    y_hit = H - kb_h - felt_h
    pps = y_hit / opt.lookahead                    # pixels per second
    lo, hi = _key_range(tr, opt.key_range)
    margin = int(W * 0.004)
    kb = Keyboard(lo, hi, W - 2 * margin, margin, H - kb_h, kb_h)
    radius = max(2, int(kb.ww * 0.18))

    # ---------------------------------------------------------------- static layers
    top, bot = np.array(_hex(theme[4]), np.float32), np.array(_hex(theme[5]), np.float32)
    g = np.linspace(0, 1, H, dtype=np.float32)[:, None]
    bg = (top * (1 - g) + bot * g)[:, None, :].repeat(W, 1).astype(np.uint8)
    for p in range(lo, hi + 1):                        # lane guides
        if p % 12 in (0, 5):                           # left edge of every C and F
            x = int(kb.x[p][0])
            c = (60, 52, 48) if p % 12 == 0 else (38, 33, 30)
            cv2.line(bg, (x, 0), (x, y_hit), _mix(c, tuple(int(v) for v in top), 0.0), 1)
    # felt strip
    bg[y_hit:y_hit + felt_h] = (30, 30, 140)
    bg[y_hit:y_hit + 1] = (60, 60, 200)

    kb_img = _draw_keyboard(kb, W, kb_h, names, S)
    # pressed-key patches (per hand, white/black)
    wpatch, bpatch = {}, {}
    wh = kb_h
    for hnd in "LR":
        c = np.array(col[(hnd, False)], np.float32)
        gg = np.linspace(0.78, 1.0, wh, dtype=np.float32)[:, None, None]
        p = (c[None, None, :] * gg).repeat(int(math.ceil(kb.ww)) + 2, 1)
        p[-max(2, int(6 * S)):] *= 0.75
        wpatch[hnd] = np.clip(p, 0, 255).astype(np.uint8)
        c2 = np.array(col[(hnd, True)], np.float32)
        gg = np.linspace(0.85, 1.05, kb.bh, dtype=np.float32)[:, None, None]
        p = (c2[None, None, :] * gg).repeat(int(math.ceil(kb.bw)) + 2, 1)
        bpatch[hnd] = np.clip(p, 0, 255).astype(np.uint8)

    # glow sprites
    def glow(color, w, h, k=1.0):
        yy, xx = np.mgrid[-1:1:complex(0, h), -1:1:complex(0, w)].astype(np.float32)
        a = np.exp(-(xx ** 2 * 3.5 + yy ** 2 * 3.5)) * k
        return a[:, :, None] * np.array(color, np.float32)[None, None, :]
    gw, gh = int(kb.ww * 3.2), int(90 * S)
    glows = {h: glow(_shade(col[(h, False)], 1.1), gw, gh, 0.85) for h in "LR"}
    flashes = {h: glow(_mix(col[(h, False)], (255, 255, 255), 0.6), gw, gh * 2, 1.0) for h in "LR"}

    # label sprites
    lab_size_w = max(8, int(kb.ww * 0.42))
    lab_size_b = max(7, int(kb.bw * 0.52))
    lab_cache = {}

    def label(p):
        key = p
        if key not in lab_cache:
            nm = names[p % 12] + (str(p // 12 - 1) if opt.labels == "octave" else "")
            avail = (kb.bw if Keyboard.is_black(p) else kb.ww) * 0.86 - 3
            size = lab_size_w
            spr = _text_sprite(nm, size, (20, 20, 28))
            while spr[1].shape[1] > avail and size > 7:     # shrink until it fits the bar
                size -= 1
                spr = _text_sprite(nm, size, (20, 20, 28))
            if opt.labels == "octave" and size < 10:       # too tight: drop the octave digit
                nm, size = names[p % 12], lab_size_w
                spr = _text_sprite(nm, size, (20, 20, 28))
                while spr[1].shape[1] > avail and size > 7:
                    size -= 1
                    spr = _text_sprite(nm, size, (20, 20, 28))
            lab_cache[key] = spr
        return lab_cache[key]

    key_lab_cache = {}

    def key_label(p):
        if p not in key_lab_cache:
            key_lab_cache[p] = _text_sprite(names[p % 12], max(8, int(kb.ww * 0.40)),
                                            (255, 255, 255))
        return key_lab_cache[p]

    title = opt.title or ""
    title_big = _text_sprite(title, int(54 * S)) if title else None
    title_small = _text_sprite(title, int(24 * S), (220, 225, 235)) if title else None
    speed_tag = _text_sprite(f"{int(round(sp * 100))}% speed", int(20 * S), (255, 210, 120)) \
        if abs(sp - 1) > 1e-6 else None
    pedal_on = _text_sprite("PEDAL", int(18 * S), (20, 20, 28))
    pedal_off = _text_sprite("PEDAL", int(18 * S), (110, 115, 130))
    time_cache = {}

    def fmt(t):
        t = max(0, int(t))
        return f"{t // 60}:{t % 60:02d}"

    music_len = total - lead - 1.5

    # ---------------------------------------------------------------- audio track
    tmp_audio = None
    if audio_path:
        tmp_audio = out_path + ".audio.m4a"
        af = [f"adelay={int(lead * 1000)}:all=1"]
        if abs(sp - 1) > 1e-6:
            af.insert(0, _atempo_chain(sp))
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", audio_path, "-vn", "-ac", "2",
                        "-ar", "44100", "-af", ",".join(af), "-c:a", "aac", "-b:a", "192k",
                        tmp_audio], check=True)

    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{W}x{H}", "-r", str(fps), "-i", "-"]
    if tmp_audio:
        cmd += ["-i", tmp_audio, "-c:a", "copy"]
    cmd += ["-c:v", "libx264", "-preset", opt.preset, "-crf", str(opt.crf),
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-t", f"{total:.3f}", out_path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    rng = np.random.default_rng(7)
    parts = []                                            # [x, y, vx, vy, life, b, g, r]
    kb_y = H - kb_h

    try:
        for fi in range(n_frames):
            t = fi / fps
            frame = bg.copy()
            notes_area = frame[:y_hit]

            # ---- visible notes
            i0 = bisect.bisect_left(starts, t - max_dur - 0.01)
            i1 = bisect.bisect_right(starts, t + opt.lookahead + 0.05)
            active = []
            vis = []
            for i in range(i0, i1):
                if ends[i] <= t:
                    continue
                vis.append(i)
                if starts[i] <= t:
                    active.append(i)
            # white-key notes first, black on top (they're narrower)
            vis.sort(key=lambda i: Keyboard.is_black(pitches[i]))
            for i in vis:
                p = pitches[i]
                blk = Keyboard.is_black(p)
                x0, x1 = kb.x[p]
                pad = max(1.0, kb.ww * 0.06)
                x0, x1 = x0 + pad, x1 - pad
                yb = y_hit - (starts[i] - t) * pps
                yt = y_hit - (ends[i] - t) * pps
                c = col[(hands[i], blk)]
                vf = 0.82 + 0.18 * (vels[i] / 127.0)
                c = _shade(c, vf)
                is_on = starts[i] <= t
                if is_on:
                    c = _mix(c, (255, 255, 255), 0.25)
                border = _shade(c, 0.55)
                _round_rect(notes_area, x0, yt, x1, yb, radius, border)
                bwid = max(1, int(1.6 * S))
                _round_rect(notes_area, x0 + bwid, yt + bwid, x1 - bwid, yb - bwid,
                            max(1, radius - bwid), c)
                hl = _mix(c, (255, 255, 255), 0.35)
                hx = x0 + bwid + max(1, int((x1 - x0) * 0.12))
                if yb - yt > 3 * radius:
                    cv2.line(notes_area, (int(hx), int(yt + radius)),
                             (int(hx), int(yb - radius)), hl, max(1, int(1.5 * S)),
                             cv2.LINE_AA)
                if opt.labels != "none" and yb - yt > lab_size_w + 6:
                    spr = label(p)
                    lh, lw = spr[1].shape[:2]
                    ly = int(min(yb, y_hit) - lh - 5 * S)
                    if ly > yt + 2:
                        _blit(notes_area, spr, int((x0 + x1) / 2 - lw / 2), ly)

            # ---- keyboard
            frame[kb_y:] = kb_img
            pressed = {}
            for i in active:
                pressed[pitches[i]] = (hands[i], starts[i])
            for p, (hnd, st) in pressed.items():
                if not Keyboard.is_black(p):
                    x0, x1 = kb.x[p]
                    xi0, xi1 = int(round(x0)) + 1, int(round(x1))
                    frame[kb_y + 1:H - 1, xi0:xi1] = wpatch[hnd][1:kb_h - 1, :xi1 - xi0]
                    spr = key_label(p)
                    lh, lw = spr[1].shape[:2]
                    _blit(frame, spr, int((x0 + x1) / 2 - lw / 2), H - lh - int(10 * S))
            if any(not Keyboard.is_black(p) for p in pressed):    # restore black keys on top
                for p in range(lo, hi + 1):
                    if Keyboard.is_black(p):
                        x0, x1 = kb.x[p]
                        xi0, xi1 = int(round(x0)), int(round(x1)) + 2
                        frame[kb_y:kb_y + kb.bh + 3, xi0:xi1] = kb_img[:kb.bh + 3, xi0:xi1]
            for p, (hnd, st) in pressed.items():
                if Keyboard.is_black(p):
                    x0, x1 = kb.x[p]
                    xi0, xi1 = int(round(x0)) + 1, int(round(x1))
                    frame[kb_y:kb_y + kb.bh, xi0:xi1] = bpatch[hnd][:, :xi1 - xi0]

            # ---- hit-line glow, flashes, particles
            for p, (hnd, st) in pressed.items():
                x0, x1 = kb.x[p]
                cx = int((x0 + x1) / 2)
                _add(frame, glows[hnd], cx - gw // 2, y_hit - gh // 2, 0.55)
                age = t - st
                if age < 0.18:
                    _add(frame, flashes[hnd], cx - gw // 2, y_hit - gh, 0.55 * (1 - age / 0.18))
                if opt.particles and rng.random() < 0.55:
                    c = _mix(col[(hnd, False)], (255, 255, 255), 0.5)
                    parts.append([cx + rng.uniform(-kb.ww * 0.3, kb.ww * 0.3), y_hit - 2,
                                  rng.uniform(-25, 25) * S, -rng.uniform(60, 190) * S,
                                  1.0, *c])
            if parts:
                dt = 1.0 / fps
                alive = []
                for q in parts:
                    q[0] += q[2] * dt; q[1] += q[3] * dt; q[4] -= dt * 1.4
                    if q[4] > 0 and q[1] > 0:
                        cc = tuple(int(v * q[4]) for v in q[5:8])
                        cv2.circle(frame, (int(q[0]), int(q[1])), max(1, int(2.2 * S * q[4] + 0.5)),
                                   cc, -1, cv2.LINE_AA)
                        alive.append(q)
                parts = alive[-1500:]

            # ---- HUD
            mt = t - lead
            prog = min(1.0, max(0.0, mt / music_len)) if music_len > 0 else 0
            cv2.rectangle(frame, (0, 0), (W, max(3, int(4 * S))), (40, 40, 48), -1)
            cv2.rectangle(frame, (0, 0), (int(W * prog), max(3, int(4 * S))),
                          col[("R", False)], -1)
            if title_small:
                _blit(frame, title_small, int(24 * S), int(18 * S), 0.9)
            ts = f"{fmt(mt)} / {fmt(music_len)}"
            if ts not in time_cache:
                time_cache.clear()
                time_cache[ts] = _text_sprite(ts, int(22 * S), (200, 205, 215), bold=False)
            spr = time_cache[ts]
            _blit(frame, spr, W - spr[1].shape[1] - int(24 * S), int(18 * S))
            if speed_tag:
                _blit(frame, speed_tag, W - speed_tag[1].shape[1] - int(24 * S), int(50 * S))
            if sustain:
                k = bisect.bisect_right(sus_starts, t) - 1
                down = k >= 0 and sustain[k][1] > t
                px, py = int(24 * S), int(54 * S) if title_small else int(18 * S)
                pw, ph = int(84 * S), int(30 * S)
                _round_rect(frame, px, py, px + pw, py + ph, ph // 2,
                            (120, 220, 255) if down else (48, 44, 42))
                spr = pedal_on if down else pedal_off
                _blit(frame, spr, px + (pw - spr[1].shape[1]) // 2,
                      py + (ph - spr[1].shape[0]) // 2)
            if title_big and t < lead + 0.5:
                op = min(1.0, t / 0.4) * min(1.0, max(0.0, (lead + 0.5 - t) / 0.8))
                _blit(frame, title_big, (W - title_big[1].shape[1]) // 2,
                      int(H * 0.33), op)

            proc.stdin.write(frame.tobytes())
            if progress and fi % max(1, fps) == 0:
                progress(fi / n_frames, f"Rendering video {int(100 * fi / n_frames)}%")
    finally:
        proc.stdin.close()
        proc.wait()
        if tmp_audio and os.path.exists(tmp_audio):
            os.remove(tmp_audio)
    if proc.returncode != 0:
        raise RuntimeError("ffmpeg failed while encoding the video")
    return out_path


def _draw_keyboard(kb: Keyboard, W: int, kb_h: int, names, S) -> np.ndarray:
    img = np.zeros((kb_h, W, 3), np.uint8)
    img[:] = (18, 18, 22)
    # white keys
    gwh = np.linspace(0.86, 1.0, kb_h, dtype=np.float32)[:, None]
    for p in range(kb.lo, kb.hi + 1):
        if Keyboard.is_black(p):
            continue
        x0, x1 = kb.x[p]
        xi0, xi1 = int(round(x0)) + 1, int(round(x1))
        col = (gwh * 250).astype(np.uint8)[:, :, None].repeat(3, 2)
        img[1:kb_h - 1, xi0:xi1] = col[1:kb_h - 1].repeat(xi1 - xi0, 1)
        img[kb_h - max(2, int(5 * S)):kb_h - 1, xi0:xi1] = (200, 200, 205)
        if p % 12 == 0:   # C labels with octave number
            spr = _text_sprite(f"C{p // 12 - 1}", max(8, int(kb.ww * 0.36)), (120, 120, 130))
            lh, lw = spr[1].shape[:2]
            _blit(img, spr, int((x0 + x1) / 2 - lw / 2), kb_h - lh - int(10 * S))
    # black keys
    for p in range(kb.lo, kb.hi + 1):
        if not Keyboard.is_black(p):
            continue
        x0, x1 = kb.x[p]
        xi0, xi1 = int(round(x0)), int(round(x1)) + 1
        cv2.rectangle(img, (xi0 - 1, 0), (xi1, kb.bh + 2), (8, 8, 10), -1)
        g = np.linspace(28, 52, kb.bh, dtype=np.float32)[:, None, None]
        img[0:kb.bh, xi0 + 1:xi1 - 1] = g.repeat(xi1 - xi0 - 2, 1).repeat(3, 2).astype(np.uint8)
        cap = max(3, int(kb.bh * 0.08))
        img[kb.bh - cap:kb.bh, xi0 + 1:xi1 - 1] = (70, 70, 76)
        hx = xi0 + 2 + max(1, (xi1 - xi0) // 5)
        cv2.line(img, (hx, 2), (hx, kb.bh - cap - 2), (80, 80, 86), 1)
    # top shadow
    sh = max(4, int(10 * S))
    a = np.linspace(0.55, 0.0, sh, dtype=np.float32)[:, None, None]
    img[:sh] = (img[:sh].astype(np.float32) * (1 - a)).astype(np.uint8)
    return img
```

### `piano_tutor/pipeline.py`

```python
"""End-to-end: audio/video/MIDI in  ->  tutorial MP4 + MIDI out."""
from __future__ import annotations

import os
import time

from .hands import assign_hands
from .render import RenderOptions, render_video
from .transcribe import transcribe, write_midi


def make_tutorial(input_path: str, out_dir: str = ".", engine: str = "transkun",
                  device: str = "cpu", split: int | None = None,
                  opt: RenderOptions | None = None, progress=None,
                  min_velocity: int = 0) -> dict:
    opt = opt or RenderOptions()
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(input_path))[0]
    if not opt.title:
        opt.title = stem.replace("_", " ")

    t0 = time.time()
    if progress:
        progress(0.02, "Loading audio...")
    tr = transcribe(input_path, engine=engine, device=device, progress=progress)
    if min_velocity:
        tr.notes = [n for n in tr.notes if n.velocity >= min_velocity]
    t1 = time.time()
    assign_hands(tr.notes, split)

    midi_path = os.path.join(out_dir, f"{stem}.mid")
    write_midi(tr, midi_path)

    is_midi = input_path.lower().endswith((".mid", ".midi"))
    suffix = "" if abs(opt.speed - 1) < 1e-6 else f"_{int(round(opt.speed * 100))}pct"
    video_path = os.path.join(out_dir, f"{stem}_piano_tutorial{suffix}.mp4")

    def rp(f, msg):
        if progress:
            progress(0.35 + 0.65 * f, msg)
    render_video(tr, None if is_midi else input_path, video_path, opt, progress=rp)
    t2 = time.time()
    return {
        "video": video_path,
        "midi": midi_path,
        "notes": len(tr.notes),
        "pedal_presses": len(tr.pedals.get(64, [])),
        "transcribe_seconds": round(t1 - t0, 1),
        "render_seconds": round(t2 - t1, 1),
    }
```

### `make_video.py`

```python
#!/usr/bin/env python3
"""Piano Tutor — turn a piano recording into a falling-notes tutorial video.

Examples
  python piano_tutor.py song.mp3
  python piano_tutor.py performance.mp4 --speed 0.5            # half-speed practice video
  python piano_tutor.py song.wav --theme neon --labels octave --range auto
  python piano_tutor.py song.mid                               # render an existing MIDI
"""
import argparse
import sys

from piano_tutor.pipeline import make_tutorial
from piano_tutor.render import THEMES, RenderOptions


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="audio (mp3/wav/m4a/flac...), video (mp4/mov/webm...) or MIDI file")
    ap.add_argument("-o", "--out-dir", default="output")
    ap.add_argument("--engine", choices=["transkun", "basicpitch"], default="transkun",
                    help="transcription model (transkun = most accurate, includes pedal)")
    ap.add_argument("--device", default="cpu", help="cpu | cuda | mps")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed, e.g. 0.5 for practice")
    ap.add_argument("--lookahead", type=float, default=2.6, help="seconds of notes visible on screen")
    ap.add_argument("--theme", choices=list(THEMES), default="classic")
    ap.add_argument("--labels", choices=["none", "name", "octave"], default="name",
                    help="text on falling notes")
    ap.add_argument("--flats", action="store_true", help="use flats (Bb) instead of sharps (A#)")
    ap.add_argument("--range", dest="key_range", choices=["full", "auto"], default="full",
                    help="full 88-key keyboard or zoom to the notes used")
    ap.add_argument("--split", type=int, default=None,
                    help="fixed hand split MIDI pitch (e.g. 60 = middle C). Default: smart tracking")
    ap.add_argument("--resolution", default="1920x1080", help="WxH, e.g. 1280x720 or 3840x2160")
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--title", default="")
    ap.add_argument("--no-particles", action="store_true")
    args = ap.parse_args()

    w, h = map(int, args.resolution.lower().split("x"))
    opt = RenderOptions(width=w, height=h, fps=args.fps, lookahead=args.lookahead,
                        speed=args.speed, theme=args.theme, labels=args.labels,
                        flats=args.flats, key_range=args.key_range, title=args.title,
                        particles=not args.no_particles)

    def progress(f, msg):
        sys.stdout.write(f"\r[{int(f * 100):3d}%] {msg:<50}")
        sys.stdout.flush()

    res = make_tutorial(args.input, args.out_dir, engine=args.engine, device=args.device,
                        split=args.split, opt=opt, progress=progress)
    print("\n")
    for k, v in res.items():
        print(f"  {k:20s} {v}")


if __name__ == "__main__":
    main()
```
