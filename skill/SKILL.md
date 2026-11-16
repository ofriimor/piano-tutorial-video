---
name: piano-tutorial-video
description: Turn a piano recording (audio or video), a YouTube link or a MIDI file into a falling-notes tutorial video showing every key, hand, note length and the sustain pedal, with a realistic piano soundtrack, plus a MIDI.
---

# Piano tutorial video

Input: an attached recording (mp3, wav, m4a, flac, mp4, mov, webm…), a YouTube/other link, or a MIDI file.
Output: a 1080p60 falling-notes MP4 (Synthesia style) and a two-track MIDI (Right Hand / Left Hand + pedal).

The tool lives at https://github.com/ofriimor/piano-tutorial-video. Do **not** rewrite it; clone and run it.

## 1. Set up (about 30 s; skip if `~/piano-tutorial-video` already exists this session)

```bash
git clone -q --depth 1 https://github.com/ofriimor/piano-tutorial-video ~/piano-tutorial-video \
  && pip install --break-system-packages -q -r ~/piano-tutorial-video/requirements.txt 2>&1 | grep -v -i "warn\|notice"; which ffmpeg
```

No torch is needed: the transcription model ships in the repo and runs with OpenVINO.

## 2. Run

```bash
cd ~/piano-tutorial-video && python3 make_video.py "<file or link>" -o ~/out --title "<Song title>"
```

- **Links:** pass the URL straight in. The tool downloads the audio with yt-dlp and uses the video title.
  If it reports that the site is blocked (common in cloud workspaces), and a
  `mcp__remote-devices__device_bash` tool is available, run
  `yt-dlp -f bestaudio -o "%(title)s.%(ext)s" "<link>"` on the person's computer, stage that file
  and use it as input. Otherwise ask them to upload the audio or video file.
- **Soundtrack:** `--audio auto` (default) keeps the original recording for uploaded files and uses
  the realistic sampled concert grand for links, MIDI files and practice speeds.
  Force it with `--audio piano` or `--audio original`. For a song with vocals or a band,
  `--audio piano` gives a clean piano version.
- **Time:** on 2 cores, about 1 s per second of music at 1080p60 (transcription about 0.45×
  real time, rendering about 0.4× real time). For pieces over about 4 minutes, run it in the
  background with a long timeout, or add `--fast` (bf16 + 30 fps, about 2× faster).
- **Options:** `--speed 0.5` (practice), `--labels none|name|octave`, `--flats`,
  `--range auto` (zoom the keyboard), `--theme classic|neon|warm`, `--split 60` (fixed hand split),
  `--lookahead 2.6`, `--resolution 1280x720`, `--fps 30`.

## 3. Check (one frame is enough)

```bash
ffmpeg -v error -ss 12 -i ~/out/<video>.mp4 -frames:v 1 -vf scale=960:-1 ~/out/check.png
```

Look at it with Read. Bars should land on keys, pressed keys should light up in the hand colour,
and the PEDAL pill should show when the pedal is used. Then sanity-check the printed note count:
near zero means no audible piano; a huge count on a simple piece means vocals or other instruments.

## 4. Deliver

Send the MP4 and the `.mid` with SendUserFile. Write one line with the note count, left/right
split and pedal presses. Offer a half-speed practice version, `--range auto`, or other themes.

## Tell the person honestly

- Accuracy is excellent on clean solo piano. Vocals, band or heavy reverb add wrong or missing
  notes, so suggest a piano cover of the song.
- Hands are inferred from the audio; `--split` overrides that. No fingering is shown.
- To correct notes or hands, they can edit the MIDI in MuseScore and send it back; then run
  `make_video.py fixed.mid`, which keeps their hand tracks and uses the piano sound.

## Changing the look

Everything visual is in `piano_tutor/render.py`: `THEMES`, `RenderOptions` defaults,
`_draw_keyboard`, and the frame loop (bars → keyboard → glow/particles → HUD). Edit it in the
clone, re-run, and re-check a frame.
