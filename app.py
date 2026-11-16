#!/usr/bin/env python3
"""Piano Tutor web app: upload a piano recording or paste a YouTube link -> tutorial video.

    pip install gradio
    python app.py            # then open http://127.0.0.1:7860
"""
import tempfile

import gradio as gr

from piano_tutor.pipeline import make_tutorial
from piano_tutor.render import THEMES, RenderOptions

RES = {"720p (fast)": (1280, 720), "1080p": (1920, 1080), "4K (slow)": (3840, 2160)}
AUDIO = {"Auto": "auto", "Original recording": "original", "Concert grand (re-played)": "piano"}


def run(file, url, audio, speed, theme, labels, key_range, resolution, fps, lookahead, title,
        fast, progress=gr.Progress()):
    src = (url or "").strip() or (file if isinstance(file, str) else getattr(file, "name", None))
    if not src:
        raise gr.Error("Upload a file or paste a link first.")
    w, h = RES[resolution]
    opt = RenderOptions(width=w, height=h, fps=int(fps), lookahead=float(lookahead),
                        speed=float(speed), theme=theme, labels=labels,
                        key_range=key_range, title=title.strip())
    out_dir = tempfile.mkdtemp(prefix="piano_tutor_")
    try:
        res = make_tutorial(src, out_dir, opt=opt, audio=AUDIO[audio],
                            precision="bf16" if fast else "f32",
                            progress=lambda f, m: progress(f, desc=m))
    except RuntimeError as e:
        raise gr.Error(str(e))
    info = (f"**{res['notes']} notes** ({res['left_hand']} left / {res['right_hand']} right) · "
            f"**{res['pedal_presses']}** pedal presses · sound: {res['audio']} · "
            f"done in {res['total_seconds']} s")
    return res["video"], res["midi"], info


with gr.Blocks(title="Piano Tutor", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🎹 Piano Tutor\nUpload a piano recording or paste a YouTube link. Every note, "
                "its timing, length, loudness and the sustain pedal are transcribed and rendered "
                "as a falling-notes tutorial video.")
    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.File(label="Song (mp3, wav, m4a, flac, mp4, mov, webm, or .mid)",
                          file_types=["audio", "video", ".mid", ".midi"])
            url = gr.Textbox(label="…or a YouTube link", placeholder="https://www.youtube.com/watch?v=…")
            title = gr.Textbox(label="Title shown in the video (optional)")
            audio = gr.Radio(list(AUDIO), value="Auto", label="Sound")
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
                fast = gr.Checkbox(False, label="Fast transcription (bf16, near-identical notes)")
            go = gr.Button("Create tutorial video", variant="primary")
        with gr.Column(scale=2):
            vid = gr.Video(label="Tutorial video")
            midi = gr.File(label="MIDI (left/right-hand tracks, opens in Synthesia / MuseScore)")
            info = gr.Markdown()
    go.click(run, [inp, url, audio, speed, theme, labels, key_range, resolution, fps, lookahead,
                   title, fast], [vid, midi, info])

if __name__ == "__main__":
    demo.queue().launch()
