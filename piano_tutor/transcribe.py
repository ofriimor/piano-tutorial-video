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
