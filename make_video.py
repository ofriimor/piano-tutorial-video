#!/usr/bin/env python3
"""Piano Tutor — turn a piano recording into a falling-notes tutorial video.

Examples
  python piano_tutor.py song.mp3
  python piano_tutor.py performance.mp4 --speed 0.5            # half-speed practice video
  python piano_tutor.py song.wav --theme neon --labels octave --range auto
  python piano_tutor.py song.mid                               # render an existing MIDI
"""
import argparse
import sys

from piano_tutor.pipeline import make_tutorial
from piano_tutor.render import THEMES, RenderOptions


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="audio (mp3/wav/m4a/flac...), video (mp4/mov/webm...) or MIDI file")
    ap.add_argument("-o", "--out-dir", default="output")
    ap.add_argument("--engine", choices=["transkun", "basicpitch"], default="transkun",
                    help="transcription model (transkun = most accurate, includes pedal)")
    ap.add_argument("--device", default="cpu", help="cpu | cuda | mps")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed, e.g. 0.5 for practice")
    ap.add_argument("--lookahead", type=float, default=2.6, help="seconds of notes visible on screen")
    ap.add_argument("--theme", choices=list(THEMES), default="classic")
    ap.add_argument("--labels", choices=["none", "name", "octave"], default="name",
                    help="text on falling notes")
    ap.add_argument("--flats", action="store_true", help="use flats (Bb) instead of sharps (A#)")
    ap.add_argument("--range", dest="key_range", choices=["full", "auto"], default="full",
                    help="full 88-key keyboard or zoom to the notes used")
    ap.add_argument("--split", type=int, default=None,
                    help="fixed hand split MIDI pitch (e.g. 60 = middle C). Default: smart tracking")
    ap.add_argument("--resolution", default="1920x1080", help="WxH, e.g. 1280x720 or 3840x2160")
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--title", default="")
    ap.add_argument("--no-particles", action="store_true")
    args = ap.parse_args()

    w, h = map(int, args.resolution.lower().split("x"))
    opt = RenderOptions(width=w, height=h, fps=args.fps, lookahead=args.lookahead,
                        speed=args.speed, theme=args.theme, labels=args.labels,
                        flats=args.flats, key_range=args.key_range, title=args.title,
                        particles=not args.no_particles)

    def progress(f, msg):
        sys.stdout.write(f"\r[{int(f * 100):3d}%] {msg:<50}")
        sys.stdout.flush()

    res = make_tutorial(args.input, args.out_dir, engine=args.engine, device=args.device,
                        split=args.split, opt=opt, progress=progress)
    print("\n")
    for k, v in res.items():
        print(f"  {k:20s} {v}")


if __name__ == "__main__":
    main()
