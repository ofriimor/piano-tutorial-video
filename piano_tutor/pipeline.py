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
