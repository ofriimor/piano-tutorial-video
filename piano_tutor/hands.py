"""Left/right hand separation.

A transcription only tells us *which keys*, not *which hand*.  We split with a
dynamic-programming tracker: notes struck together form a chord; for every chord
we try every split point (everything below -> left hand, above -> right hand) and
pick the one minimising
    * distance of each hand's notes to that hand's recent position,
    * span of each hand (a hand can't stretch beyond ~a 10th),
    * hand crossing / both hands on the same note region.
Hand positions then glide toward the notes they just played.
"""
from __future__ import annotations

from .transcribe import Note

CHORD_WINDOW = 0.035   # notes within 35 ms are "together"
MAX_SPAN = 16          # semitones a hand can comfortably cover


def _group_chords(notes: list[Note]) -> list[list[Note]]:
    groups, cur = [], []
    for n in sorted(notes, key=lambda n: (n.start, n.pitch)):
        if cur and n.start - cur[0].start > CHORD_WINDOW:
            groups.append(cur); cur = []
        cur.append(n)
    if cur:
        groups.append(cur)
    return groups


def assign_hands(notes: list[Note], split: int | None = None) -> None:
    """Fill note.hand in place.  If `split` is given, use a fixed split pitch instead."""
    if not notes:
        return
    if split is not None:
        for n in notes:
            n.hand = "L" if n.pitch < split else "R"
        return

    pitches = sorted(n.pitch for n in notes)
    lo = pitches[len(pitches) // 10]
    hi = pitches[(len(pitches) * 9) // 10]
    left_c, right_c = float(min(lo, 55)), float(max(hi, 67))
    if right_c - left_c < 8:
        left_c, right_c = left_c - 6, right_c + 6

    # notes still sounding per hand (for span checks against held keys)
    held = {"L": [], "R": []}
    for chord in _group_chords(notes):
        t = chord[0].start
        for h in held:
            held[h] = [n for n in held[h] if n.end > t + 0.05]
        chord.sort(key=lambda n: n.pitch)
        best, best_cost = 0, float("inf")
        for k in range(len(chord) + 1):          # chord[:k] -> L, chord[k:] -> R
            L = [n.pitch for n in chord[:k]] + [n.pitch for n in held["L"]]
            R = [n.pitch for n in chord[k:]] + [n.pitch for n in held["R"]]
            cost = 0.0
            for n in chord[:k]:
                cost += abs(n.pitch - left_c)
            for n in chord[k:]:
                cost += abs(n.pitch - right_c)
            for grp in (L, R):
                if grp:
                    span = max(grp) - min(grp)
                    if span > MAX_SPAN:
                        cost += 40 * (span - MAX_SPAN)
            if L and R and max(L) >= min(R):   # crossing
                cost += 25
            # each hand plays at most 5 fingers
            if len(L) > 5: cost += 30 * (len(L) - 5)
            if len(R) > 5: cost += 30 * (len(R) - 5)
            if cost < best_cost:
                best, best_cost = k, cost
        for i, n in enumerate(chord):
            n.hand = "L" if i < best else "R"
        Lp = [n.pitch for n in chord[:best]]
        Rp = [n.pitch for n in chord[best:]]
        if Lp:
            left_c = 0.5 * left_c + 0.5 * (sum(Lp) / len(Lp))
            held["L"] += chord[:best]
        if Rp:
            right_c = 0.5 * right_c + 0.5 * (sum(Rp) / len(Rp))
            held["R"] += chord[best:]
        # keep hand centres apart
        if right_c - left_c < 5:
            mid = (right_c + left_c) / 2
            left_c, right_c = mid - 2.5, mid + 2.5
