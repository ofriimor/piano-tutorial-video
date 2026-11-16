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
    crf: int = 20
    preset: str = "ultrafast"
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
    return (min(255, max(0, int(c[0] * f))), min(255, max(0, int(c[1] * f))),
            min(255, max(0, int(c[2] * f))))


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


def _timeline(tr: Transcription, opt: RenderOptions):
    sp = opt.speed
    first = min((n.start for n in tr.notes), default=0.0) / sp
    last = max((n.end for n in tr.notes), default=tr.duration) / sp
    lead = max(0.0, opt.lookahead + 1.0 - first)   # silence before music so notes can fall in
    total = lead + max(last, tr.duration / sp) + 1.5
    return lead, total, int(math.ceil(total * opt.fps))


def _x264(opt: RenderOptions, threads: int = 0):
    args = ["-c:v", "libx264", "-preset", opt.preset, "-crf", str(opt.crf), "-pix_fmt", "yuv420p",
            "-colorspace", "smpte170m", "-color_primaries", "smpte170m",
            "-color_trc", "smpte170m", "-color_range", "tv"]
    if threads:
        args += ["-threads", str(threads)]
    return args


def render_video(tr: Transcription, audio_path: str | None, out_path: str,
                 opt: RenderOptions = RenderOptions(), progress=None,
                 audio_prepared: bool = False, workers: int = 0) -> str:
    """Render the tutorial.  audio_prepared=True means audio_path is already at the video's
    tempo (e.g. the synthesized piano), so it is only delayed, never time-stretched.

    On machines with 4+ cores the video is split into chunks rendered in parallel
    (each chunk is its own x264 encode) and joined losslessly."""
    lead, total, n_frames = _timeline(tr, opt)
    sp = opt.speed
    tmp_audio = None
    if audio_path:
        tmp_audio = out_path + ".audio.m4a"
        af = [f"adelay={int(round(lead * 1000))}:all=1"]
        if abs(sp - 1) > 1e-6 and not audio_prepared:
            af.insert(0, _atempo_chain(sp))
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", audio_path, "-vn", "-ac", "2",
                        "-ar", "48000", "-af", ",".join(af), "-c:a", "aac", "-b:a", "256k",
                        tmp_audio], check=True)
    cpu = os.cpu_count() or 1
    if not workers:
        workers = max(1, min(8, cpu // 2)) if cpu >= 4 and n_frames > 20 * opt.fps else 1
    if os.name == "nt":
        workers = 1
    try:
        if workers == 1:
            cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p",
                   "-s", f"{opt.width}x{opt.height}", "-r", str(opt.fps), "-i", "-"]
            if tmp_audio:
                cmd += ["-i", tmp_audio, "-c:a", "copy"]
            cmd += _x264(opt) + ["-movflags", "+faststart", "-t", f"{total:.3f}", out_path]
            _render_range(tr, cmd, opt, 0, n_frames, progress)
        else:
            _render_parallel(tr, tmp_audio, out_path, opt, n_frames, total, workers, progress)
    finally:
        if tmp_audio and os.path.exists(tmp_audio):
            os.remove(tmp_audio)
    return out_path


def _render_parallel(tr, tmp_audio, out_path, opt, n_frames, total, workers, progress):
    import multiprocessing as mp
    import tempfile
    import time
    ctx = mp.get_context("fork")
    n_chunks = workers
    bounds = [round(i * n_frames / n_chunks) for i in range(n_chunks + 1)]
    tdir = tempfile.mkdtemp(prefix="pt_chunks_")
    counter = ctx.Value("i", 0)
    threads = max(1, (os.cpu_count() or 2) // workers)
    procs, parts = [], []
    for k in range(n_chunks):
        part = os.path.join(tdir, f"part{k:03d}.mp4")
        parts.append(part)
        cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p",
               "-s", f"{opt.width}x{opt.height}", "-r", str(opt.fps), "-i", "-"]
        cmd += _x264(opt, threads) + [part]
        p = ctx.Process(target=_render_range,
                        args=(tr, cmd, opt, bounds[k], bounds[k + 1], None, counter))
        p.start()
        procs.append(p)
    while any(p.is_alive() for p in procs):
        time.sleep(0.5)
        if progress:
            f = counter.value / n_frames
            progress(f, f"Rendering video {int(100 * f)}%")
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError("a render worker failed")
    lst = os.path.join(tdir, "list.txt")
    with open(lst, "w") as fh:
        fh.writelines(f"file '{q}'\n" for q in parts)
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", lst]
    if tmp_audio:
        cmd += ["-i", tmp_audio, "-map", "0:v", "-map", "1:a", "-c:a", "copy"]
    cmd += ["-c:v", "copy", "-movflags", "+faststart", "-t", f"{total:.3f}", out_path]
    subprocess.run(cmd, check=True)
    for q in parts + [lst]:
        os.remove(q)
    os.rmdir(tdir)


def _render_range(tr: Transcription, cmd, opt: RenderOptions, f_start: int, f_end: int,
                  progress=None, counter=None):
    W, H, fps = opt.width, opt.height, opt.fps
    S = H / 1080.0                                   # global scale factor
    theme = THEMES.get(opt.theme, THEMES["classic"])
    col = {("R", False): _hex(theme[0]), ("R", True): _hex(theme[1]),
           ("L", False): _hex(theme[2]), ("L", True): _hex(theme[3])}
    names = NAMES_FLAT if opt.flats else NAMES_SHARP

    # ---------------------------------------------------------------- timing
    sp = opt.speed
    notes = sorted(tr.notes, key=lambda n: n.start)
    lead, total, n_frames = _timeline(tr, opt)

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

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    parts = []                                            # [x, y, vx, vy, life, b, g, r]
    kb_y = H - kb_h
    frame = np.empty_like(bg)
    warm = int(0.9 * fps)            # simulate a little before f_start so particles carry over

    try:
        for fi in range(max(0, f_start - warm), f_end):
            t = fi / fps
            rng = np.random.default_rng(fi * 7919 + 7)
            np.copyto(frame, bg)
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

            if fi < f_start:
                continue
            # BT.601 limited-range I420, done by OpenCV (multi-threaded, ~4x faster than swscale)
            proc.stdin.write(memoryview(cv2.cvtColor(frame, cv2.COLOR_BGR2YUV_I420)))
            if counter is not None and fi % 10 == 0:
                with counter.get_lock():
                    counter.value += 10
            if progress and fi % max(1, fps) == 0:
                progress(fi / n_frames, f"Rendering video {int(100 * fi / n_frames)}%")
    finally:
        proc.stdin.close()
        proc.wait()
    if proc.returncode != 0:
        raise RuntimeError("ffmpeg failed while encoding the video")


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
