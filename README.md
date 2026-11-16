# 🎹 Piano Tutor

![Piano Tutor screenshot](docs/screenshot.png)

Upload a piano recording (audio **or** video) and get a falling-notes tutorial video
showing exactly which keys to press, when, for how long, with which hand, and when to use the
sustain pedal. The original recording plays in sync.

## How it works

1. **Transcription (transkun).** [Transkun](https://github.com/Yujia-Yan/Transkun) is a state-of-the-art
   piano transcription model (Transformer + semi-CRF, trained on the MAESTRO concert-piano dataset).
   For every note it detects the **pitch, exact onset, exact release, and velocity**, and it also
   detects the **sustain, sostenuto and soft pedals**.
   Its weights ship with the pip package, so nothing extra has to be downloaded.
2. **Hand separation.** Notes struck together are grouped into chords. A tracker then decides
   which notes go to the left hand and which to the right, taking into account hand position,
   hand span (about a 10th), five fingers per hand and hand crossing.
3. **Rendering.** OpenCV draws every frame and streams it straight into ffmpeg
   (H.264, 1080p60 by default, up to 4K). The output contains:
   - falling bars whose length equals how long you hold the key,
   - colours per hand (darker shade for black keys),
   - note names on the bars,
   - keys lighting up as they are pressed,
   - a **PEDAL** indicator,
   - a progress bar, timer and title.
4. **MIDI export.** You also get a `.mid` file with separate Right Hand and Left Hand tracks plus
   the pedal. It opens in Synthesia, MuseScore (for sheet music), GarageBand or any DAW.

## Install

```bash
# 1. ffmpeg  (macOS: brew install ffmpeg | Ubuntu: sudo apt install ffmpeg | Windows: winget install ffmpeg)
# 2. Python 3.10+
pip install -r requirements.txt
```

## Use: web app

```bash
python app.py        # open http://127.0.0.1:7860, upload a song, click "Create tutorial video"
```

## Use: command line

```bash
python make_video.py song.mp3                          # 1080p60 tutorial + MIDI in ./output
python make_video.py recital.mp4 --speed 0.5           # half-speed practice version
python make_video.py song.wav --labels octave          # bars show "C4", "F#5", ...
python make_video.py song.wav --range auto             # zoom the keyboard to the notes used
python make_video.py song.wav --theme neon             # classic | neon | warm
python make_video.py song.wav --split 60               # force hands to split at middle C
python make_video.py song.mid                          # render a MIDI you already have
python make_video.py song.mp3 --device cuda            # NVIDIA GPU: transcription ~20x faster
```

| Option | Default | Description |
|---|---|---|
| `--speed` | 1.0 | Tempo of the video. The audio is time-stretched without changing pitch. |
| `--lookahead` | 2.6 | Seconds of upcoming notes visible on screen. |
| `--labels` | name | `none`, `name` or `octave`. |
| `--flats` | off | Show Bb instead of A#. |
| `--range` | full | `full` (88 keys) or `auto`. |
| `--resolution` / `--fps` | 1920x1080 / 60 | |
| `--engine` | transkun | `basicpitch` is a lighter fallback with lower accuracy and no pedal detection. |

## Speed

On a 2-core CPU a 40-second song took about 35 s to transcribe and about 35 s to render at 1080p60.
On a normal laptop, expect a 3-minute song to take a few minutes. With a GPU, transcription is
nearly instant.

## Getting the most exact result

- Use a clean **solo piano** recording. Singing, other instruments or heavy reverb add wrong notes.
- Use lossless or high-bitrate audio if you can. YouTube-quality audio works fine.
- To fix a few notes by hand, edit the exported `.mid` in MuseScore and run `python make_video.py fixed.mid`.

## Files

```
make_video.py            command-line entry point
app.py                   web UI (Gradio)
piano_tutor/
  transcribe.py          audio/video decoding, transkun / basic-pitch engines, MIDI in/out
  hands.py               left/right hand separation
  render.py              falling-notes video renderer
  pipeline.py            ties everything together
skill/SKILL.md           Claude skill: lets Claude build and run this tool in any chat
```

## Use as a Claude skill

`skill/SKILL.md` is a self-contained Claude skill. In a Claude chat, upload a piano recording and
ask for a tutorial video. Claude installs the dependencies, writes the code, renders the video,
checks a few frames, and sends back the MP4 and the MIDI file.
