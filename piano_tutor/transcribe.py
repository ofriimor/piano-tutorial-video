"""Input handling (files and URLs) + piano transcription.

Engines
-------
transkun        (default) transkun v2 (Yan & Duan, 2024), state of the art on MAESTRO:
                onset, offset, velocity and sustain / soft pedal.  Runs through
                OpenVINO (piano_tutor.engine): identical notes to the PyTorch model,
                no torch install needed, ~1.6x faster on CPU.
transkun-torch  the original PyTorch transkun package (needs `pip install torch transkun`);
                use with --device cuda on an NVIDIA GPU.
basicpitch      Spotify Basic Pitch fallback.  Less accurate on piano, no pedal.
"""
from __future__ import annotations

import os
import re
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


# ----------------------------------------------------------------------------- URLs
URL_RE = re.compile(r"^(https?://|www\.)", re.I)


def is_url(s: str) -> bool:
    return bool(URL_RE.match(s.strip()))


def fetch_url(url: str, out_dir: str) -> tuple[str, str]:
    """Download the audio of a YouTube (or any yt-dlp supported) link -> (path, title)."""
    try:
        import yt_dlp
    except ImportError as e:
        raise RuntimeError("Links need yt-dlp:  pip install yt-dlp") from e
    os.makedirs(out_dir, exist_ok=True)
    opts = {
        "format": "bestaudio/best",
        "noplaylist": True,
        "quiet": True,
        "noprogress": True,
        "no_warnings": True,
        "outtmpl": os.path.join(out_dir, "%(id)s.%(ext)s"),
        "retries": 3,
    }
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)
            path = ydl.prepare_filename(info)
    except Exception as e:  # network blocked, private video, ...
        msg = str(e)
        if "403" in msg or "proxy" in msg.lower() or "Tunnel" in msg:
            raise RuntimeError(
                "Could not reach the video site from this machine (network blocks it). "
                "Run the tool on a computer with normal internet access, or download the "
                "audio yourself and pass the file instead.") from e
        raise RuntimeError(f"Could not download {url}: {msg}") from e
    title = (info.get("track") or info.get("title") or "").strip()
    return path, title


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


def _atempo_chain(speed: float) -> str:
    parts, s = [], speed
    while s < 0.5:
        parts.append("atempo=0.5"); s /= 0.5
    while s > 2.0:
        parts.append("atempo=2.0"); s /= 2.0
    parts.append(f"atempo={s:.5f}")
    return ",".join(parts)


# ----------------------------------------------------------------------------- engines
def _transcribe_transkun(audio_path: str, precision: str = "f32", progress=None) -> Transcription:
    from .engine import get_model
    audio = load_audio(audio_path, sr=44100, channels=2)
    if progress:
        progress(0.05, "Listening to every note...")
    model = get_model(precision)
    est = model.transcribe(audio, progress=(lambda f: progress(0.05 + 0.25 * f,
                                                              f"Listening to every note {int(100 * f)}%"))
                           if progress else None)
    return _from_events(est, len(audio) / 44100)


def _from_events(est, duration) -> Transcription:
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
    return Transcription(notes, pedals, duration=duration)


def _transcribe_transkun_torch(audio_path: str, device: str, progress=None) -> Transcription:
    import importlib.resources as ir
    import moduleconf
    import torch
    torch.set_grad_enabled(False)
    base = ir.files("transkun") / "pretrained"
    conf_mgr = moduleconf.parseFromFile(str(base / "2.0.conf"))
    model = conf_mgr["Model"].module.TransKun(conf=conf_mgr["Model"].config).to(device)
    ckpt = torch.load(str(base / "2.0.pt"), map_location=device, weights_only=False)
    model.load_state_dict(ckpt.get("best_state_dict", ckpt.get("state_dict")), strict=False)
    model.eval()
    audio = load_audio(audio_path, sr=model.fs, channels=2)
    if progress:
        progress(0.15, "Listening to every note (torch)...")
    est = model.transcribe(torch.from_numpy(audio).to(device), discardSecondHalf=False)
    return _from_events(est, len(audio) / model.fs)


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
        hand = "L" if "left" in (inst.name or "").lower() else "R"
        notes += [Note(n.pitch, n.start, n.end, n.velocity, hand) for n in inst.notes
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
    for k in pedals:                       # both hand tracks carry the same pedal: dedupe
        pedals[k] = sorted(set(pedals[k]))
    return Transcription(notes, pedals, duration=pm.get_end_time())


def transcribe(path: str, engine: str = "transkun", device: str = "cpu", precision: str = "f32",
               progress=None) -> Transcription:
    if path.lower().endswith((".mid", ".midi")):
        tr = read_midi(path)
    elif engine == "transkun":
        tr = _transcribe_transkun(path, precision, progress)
    elif engine == "transkun-torch":
        tr = _transcribe_transkun_torch(path, device, progress)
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
