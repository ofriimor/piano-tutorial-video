# 🎹 Piano Tutor

![Piano Tutor screenshot](docs/screenshot.png)

Give it a piano recording (audio **or** video), a **YouTube link**, or a MIDI file, and get a
Synthesia-style falling-notes tutorial video. It shows exactly which keys to press, when, for how
long, how hard, with which hand, and when to use the sustain pedal. The soundtrack is either the
original recording or the transcription played back on a sampled **concert grand piano**.

```bash
python make_video.py song.mp3
python make_video.py "https://www.youtube.com/watch?v=..."
```

## What makes it good

| | |
|---|---|
| **Accurate transcription** | [transkun v2](https://github.com/Yujia-Yan/Transkun) (ISMIR 2024), state of the art on the MAESTRO piano benchmark: pitch, exact onset and release, velocity, **sustain and soft pedal**. |
| **Fast, light install** | The model runs through OpenVINO with a numpy port of transkun's decoder. You get **identical notes** to the PyTorch model, **1.6× faster** on CPU, and a ~30-second `pip install` instead of a 3.5 GB torch/CUDA download. |
| **Realistic piano sound** | The Salamander Grand Piano V3 (Yamaha C5) with 8 velocity layers, sustain-pedal and damper behaviour, key-release noise, soft re-strike choking, stretch tuning and a concert-hall reverb. It sounds like a piano, not a MIDI beep. |
| **Hands** | A chord-aware tracker splits left and right hand using hand position, span, five fingers per hand and crossing. Override it with `--split 60`. |
| **Pro video** | 1080p60 by default (up to 4K), per-hand colours, note names, keys lighting up, glow and particles, a PEDAL indicator, progress bar and title. BT.601-tagged colour, H.264 + AAC. Rendering runs in parallel chunks on multi-core machines. |
| **MIDI out** | A two-track (Right Hand / Left Hand) MIDI with pedal. Opens in MuseScore (sheet music), Synthesia, GarageBand or any DAW. |

## Install

```bash
# 1. ffmpeg  (macOS: brew install ffmpeg | Ubuntu: sudo apt install ffmpeg | Windows: winget install ffmpeg)
# 2. Python 3.10+
git clone https://github.com/ofriimor/piano-tutorial-video && cd piano-tutorial-video
pip install -r requirements.txt
```

## Use: command line

```bash
python make_video.py song.mp3                              # 1080p60 tutorial + MIDI in ./output
python make_video.py "https://youtu.be/..."                # YouTube or any yt-dlp supported link
python make_video.py recital.mp4 --speed 0.5               # half-speed practice version
python make_video.py song.wav --audio piano                # re-played on the concert grand
python make_video.py song.wav --labels octave              # bars show "C4", "F#5", ...
python make_video.py song.wav --range auto                 # zoom the keyboard to the notes used
python make_video.py song.wav --theme neon                 # classic | neon | warm
python make_video.py song.wav --split 60                   # force hands to split at middle C
python make_video.py song.wav --fast                       # bf16 transcription + 30 fps
python make_video.py song.mid                              # render a MIDI you already have
```

| Option | Default | Description |
|---|---|---|
| `--audio` | auto | `original`, `piano` (sampled grand playing the transcription) or `none`. `auto` uses the original for local recordings at 1× speed, and the piano for links, MIDI files and practice speeds. |
| `--speed` | 1.0 | Tempo of the video. With the piano soundtrack, slow versions sound natural (re-played, not stretched). |
| `--lookahead` | 2.6 | Seconds of upcoming notes visible on screen. |
| `--labels` | name | `none`, `name` or `octave`. |
| `--flats` | off | Show Bb instead of A#. |
| `--range` | full | `full` (88 keys) or `auto`. |
| `--resolution` / `--fps` | 1920x1080 / 60 | |
| `--fast` | off | bf16 inference (~1.5× faster on CPUs with AVX-512/AMX, near-identical notes) and 30 fps. |
| `--workers` | auto | Parallel render processes (cores ÷ 2 on 4+ cores). |
| `--engine` | transkun | `transkun-torch` runs the original PyTorch model (use with `--device cuda`). `basicpitch` is a lighter fallback with no pedal detection. |

## Use: web app

```bash
pip install gradio
python app.py        # open http://127.0.0.1:7860, upload a song or paste a link
```

## Speed

On a 2-core cloud CPU, a 33-second piece takes about **31 s** end to end at 1080p60: 15 s to
transcribe, 4 s for the piano audio and 13 s to render. On a typical 8-core laptop, rendering
is about 4× faster thanks to parallel chunks. `--fast` roughly halves the total.

## Getting the most exact result

- Use a clean **solo piano** recording. Singing, other instruments or heavy reverb add wrong
  notes, so for a pop song, pick a piano cover on YouTube rather than the original track.
- To fix a few notes by hand, edit the exported `.mid` in MuseScore and run
  `python make_video.py fixed.mid`.

## Files

```
make_video.py              command-line entry point
app.py                     web UI (Gradio)
piano_tutor/
  transcribe.py            input files & links, engines, MIDI in/out
  engine.py                torch-free transkun: numpy front end + OpenVINO + numpy CRF decoder
  hands.py                 left/right hand separation
  synth.py                 sampled concert-grand renderer (pedal, dampers, reverb)
  render.py                falling-notes video renderer (parallel chunks)
  pipeline.py              ties everything together
  assets/transkun/         converted transkun v2 model (MIT)
  assets/salamander/       piano samples (CC-BY 3.0)
tools/                     scripts that rebuild the assets from the original sources
skill/SKILL.md             Claude skill
```

## Use as a Claude skill

`skill/SKILL.md` lets Claude run this tool in a chat. Upload a recording, or paste a link, and
ask for a tutorial video. Claude clones this repo, installs it in about 30 seconds, renders the
video, checks a frame and sends back the MP4 and the MIDI.

Credits and licences for bundled third-party components are in [NOTICE.md](NOTICE.md).
