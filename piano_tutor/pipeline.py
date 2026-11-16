"""End-to-end: audio / video / MIDI file or URL  ->  tutorial MP4 + MIDI (+ piano WAV)."""
from __future__ import annotations

import os
import re
import time

from .hands import assign_hands
from .render import RenderOptions, render_video
from .transcribe import fetch_url, is_url, transcribe, write_midi


def _slug(s: str) -> str:
    s = re.sub(r"[^\w\- ]+", "", s, flags=re.U).strip().replace(" ", "_")
    return s[:80] or "piano"


def make_tutorial(input_path: str, out_dir: str = ".", engine: str = "transkun",
                  device: str = "cpu", split: int | None = None,
                  opt: RenderOptions | None = None, progress=None,
                  min_velocity: int = 0, audio: str = "auto", precision: str = "f32",
                  workers: int = 0) -> dict:
    """audio: 'original' (the recording), 'piano' (realistic sampled grand playing the
    transcription) or 'auto' (original for local recordings at normal speed, piano for
    links, MIDI files and slowed-down practice videos)."""
    opt = opt or RenderOptions()
    os.makedirs(out_dir, exist_ok=True)
    timings = {}
    t0 = time.time()

    src = input_path
    from_url = is_url(input_path)
    if from_url:
        if progress:
            progress(0.0, "Downloading audio from the link...")
        src, title = fetch_url(input_path, os.path.join(out_dir, "_download"))
        stem = _slug(title) if title else os.path.splitext(os.path.basename(src))[0]
        if not opt.title:
            opt.title = title
        timings["download_seconds"] = round(time.time() - t0, 1)
    else:
        stem = os.path.splitext(os.path.basename(input_path))[0]
        if not opt.title:
            opt.title = stem.replace("_", " ")

    is_midi = src.lower().endswith((".mid", ".midi"))
    if audio == "auto":
        audio = "piano" if (from_url or is_midi or abs(opt.speed - 1) > 1e-6) else "original"

    t1 = time.time()
    if progress:
        progress(0.02, "Loading audio...")
    tr = transcribe(src, engine=engine, device=device, precision=precision, progress=progress)
    if min_velocity:
        tr.notes = [n for n in tr.notes if n.velocity >= min_velocity]
    timings["transcribe_seconds"] = round(time.time() - t1, 1)
    hands_given = is_midi and split is None and {n.hand for n in tr.notes} == {"L", "R"}
    if not hands_given:
        assign_hands(tr.notes, split)

    midi_path = os.path.join(out_dir, f"{stem}.mid")
    write_midi(tr, midi_path)

    suffix = "" if abs(opt.speed - 1) < 1e-6 else f"_{int(round(opt.speed * 100))}pct"
    video_path = os.path.join(out_dir, f"{stem}_piano_tutorial{suffix}.mp4")

    audio_path, prepared, wav_path = None, False, None
    if audio == "piano":
        t2 = time.time()
        if progress:
            progress(0.32, "Playing it on a concert grand...")
        from .synth import render_to_wav
        wav_path = os.path.join(out_dir, f"{stem}_piano{suffix}.wav")
        render_to_wav(tr.notes, tr.pedals, wav_path, duration=tr.duration, speed=opt.speed)
        audio_path, prepared = wav_path, True
        timings["piano_audio_seconds"] = round(time.time() - t2, 1)
    elif audio == "original" and not is_midi:
        audio_path = src

    def rp(f, msg):
        if progress:
            progress(0.35 + 0.65 * f, msg)
    t3 = time.time()
    render_video(tr, audio_path, video_path, opt, progress=rp, audio_prepared=prepared,
                 workers=workers)
    timings["render_seconds"] = round(time.time() - t3, 1)
    timings["total_seconds"] = round(time.time() - t0, 1)
    return {
        "video": video_path,
        "midi": midi_path,
        "piano_audio": wav_path,
        "audio": audio if audio_path else "none",
        "notes": len(tr.notes),
        "left_hand": sum(n.hand == "L" for n in tr.notes),
        "right_hand": sum(n.hand == "R" for n in tr.notes),
        "pedal_presses": len(tr.pedals.get(64, [])),
        "music_seconds": round(tr.duration, 1),
        **timings,
    }
