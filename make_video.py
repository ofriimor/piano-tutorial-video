#!/usr/bin/env python3
"""Piano Tutor: turn a piano recording or a YouTube link into a falling-notes tutorial video.

Examples
  python make_video.py song.mp3
  python make_video.py "https://www.youtube.com/watch?v=..."        # link: downloads the audio
  python make_video.py performance.mp4 --speed 0.5                  # half-speed practice video
  python make_video.py song.wav --audio piano                       # concert-grand re-recording
  python make_video.py song.wav --theme neon --labels octave --range auto
  python make_video.py song.mid                                     # render an existing MIDI
"""
import argparse
import sys

from piano_tutor.pipeline import make_tutorial
from piano_tutor.render import THEMES, RenderOptions


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="audio/video/MIDI file, or a YouTube (or other) link")
    ap.add_argument("-o", "--out-dir", default="output")
    ap.add_argument("--audio", choices=["auto", "original", "piano", "none"], default="auto",
                    help="soundtrack: the original recording, or the transcription played on a "
                         "sampled concert grand. auto = original for local recordings at 1x, "
                         "piano for links, MIDI and practice speeds")
    ap.add_argument("--engine", choices=["transkun", "transkun-torch", "basicpitch"],
                    default="transkun", help="transcription model (transkun = most accurate)")
    ap.add_argument("--fast", action="store_true",
                    help="bf16 transcription (~1.5x faster on modern CPUs, near-identical notes) "
                         "and 30 fps")
    ap.add_argument("--device", default="cpu", help="only for --engine transkun-torch: cpu | cuda")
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
    ap.add_argument("--fps", type=int, default=None, help="default 60 (30 with --fast)")
    ap.add_argument("--workers", type=int, default=0,
                    help="parallel render processes (default: automatic, cores/2 on 4+ cores)")
    ap.add_argument("--title", default="")
    ap.add_argument("--no-particles", action="store_true")
    args = ap.parse_args()

    w, h = map(int, args.resolution.lower().split("x"))
    fps = args.fps or (30 if args.fast else 60)
    opt = RenderOptions(width=w, height=h, fps=fps, lookahead=args.lookahead,
                        speed=args.speed, theme=args.theme, labels=args.labels,
                        flats=args.flats, key_range=args.key_range, title=args.title,
                        particles=not args.no_particles)

    tty = sys.stdout.isatty()
    last = {"stage": None, "step": -1}

    def progress(f, msg):
        if tty:
            sys.stdout.write(f"\r[{int(f * 100):3d}%] {msg:<50}")
            sys.stdout.flush()
            return
        stage = msg.split(" ")[0]          # compact log when piped (one line per stage / 25%)
        step = int(f * 4)
        if stage != last["stage"] or step != last["step"]:
            print(f"[{int(f * 100):3d}%] {msg}", flush=True)
            last.update(stage=stage, step=step)

    try:
        res = make_tutorial(args.input, args.out_dir, engine=args.engine, device=args.device,
                            split=args.split, opt=opt, progress=progress, audio=args.audio,
                            precision="bf16" if args.fast else "f32", workers=args.workers)
    except RuntimeError as e:
        sys.exit(f"\nError: {e}")
    print("\n")
    for k, v in res.items():
        print(f"  {k:20s} {v}")


if __name__ == "__main__":
    main()
