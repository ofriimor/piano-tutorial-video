#!/usr/bin/env python3
"""Piano Tutor web app: upload a piano recording -> get a falling-notes tutorial video.

    python app.py            # then open http://127.0.0.1:7860
"""
import os
import tempfile

import gradio as gr

from piano_tutor.pipeline import make_tutorial
from piano_tutor.render import THEMES, RenderOptions

RES = {"720p (fast)": (1280, 720), "1080p": (1920, 1080), "4K (slow)": (3840, 2160)}


def run(file, speed, theme, labels, key_range, resolution, fps, lookahead, title, engine,
        progress=gr.Progress()):
    if file is None:
        raise gr.Error("Upload an audio, video or MIDI file first.")
    path = file if isinstance(file, str) else file.name
    w, h = RES[resolution]
    opt = RenderOptions(width=w, height=h, fps=int(fps), lookahead=float(lookahead),
                        speed=float(speed), theme=theme, labels=labels,
                        key_range=key_range, title=title.strip())
    out_dir = tempfile.mkdtemp(prefix="piano_tutor_")
    device = "cuda" if _has_cuda() else "cpu"
    res = make_tutorial(path, out_dir, engine=engine, device=device, opt=opt,
                        progress=lambda f, m: progress(f, desc=m))
    info = (f"**{res['notes']} notes** detected · **{res['pedal_presses']}** sustain-pedal presses · "
            f"transcription {res['transcribe_seconds']}s · render {res['render_seconds']}s")
    return res["video"], res["midi"], info


def _has_cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


with gr.Blocks(title="Piano Tutor", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🎹 Piano Tutor\nUpload a **piano** recording (audio or video). "
                "Every note, its timing, length, loudness and the sustain pedal are transcribed, "
                "then rendered as a falling-notes tutorial video synced to the original sound.")
    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.File(label="Song (mp3, wav, m4a, flac, mp4, mov, webm, or .mid)",
                          file_types=["audio", "video", ".mid", ".midi"])
            title = gr.Textbox(label="Title shown in the video (optional)")
            speed = gr.Slider(0.25, 1.5, value=1.0, step=0.05, label="Playback speed (0.5 = practice)")
            with gr.Accordion("Look & feel", open=False):
                theme = gr.Dropdown(list(THEMES), value="classic", label="Color theme")
                labels = gr.Radio(["none", "name", "octave"], value="name", label="Note labels")
                key_range = gr.Radio(["full", "auto"], value="full",
                                     label="Keyboard (full 88 keys / zoom to used notes)")
                resolution = gr.Dropdown(list(RES), value="1080p", label="Resolution")
                fps = gr.Radio([30, 60], value=60, label="Frames per second")
                lookahead = gr.Slider(1.0, 6.0, value=2.6, step=0.1,
                                      label="Seconds of notes visible (lower = faster falling)")
                engine = gr.Radio(["transkun", "basicpitch"], value="transkun",
                                  label="Transcription model (transkun is far more accurate)")
            go = gr.Button("Create tutorial video", variant="primary")
        with gr.Column(scale=2):
            vid = gr.Video(label="Tutorial video")
            midi = gr.File(label="MIDI (left/right-hand tracks, opens in Synthesia / MuseScore)")
            info = gr.Markdown()
    go.click(run, [inp, speed, theme, labels, key_range, resolution, fps, lookahead, title, engine],
             [vid, midi, info])

if __name__ == "__main__":
    demo.queue().launch()
