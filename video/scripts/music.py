"""The film's sound, synthesised from code and timed from assets/data/schedule.json.

  0-19.1   the failures: a low D-minor pad, a quiet plucked ostinato (100 BPM), a soft muted thump
           on every death into lava (quieter when deaths come fast); tiny ticks on episode 3's dreams
  19.1     the first exit: the harmony turns to D major, a soft low bloom, the bass enters
  21.5-23  the greedy path: one rising note per step, 20 notes
  25.5-30  end card: the pad holds D major and fades

Run: python3 video/scripts/music.py  (writes assets/bgm/bed.wav, peak-normalised; loudness is set
afterwards with ffmpeg loudnorm, see REVIEW.md)
"""
import json
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SCHED = json.loads((ROOT / "assets" / "data" / "schedule.json").read_text())
SR, LENGTH, BPM = 44100, 30.0, 100
BEAT = 60 / BPM
N = int(SR * LENGTH)
rng = np.random.default_rng(11)
FIRST_EXIT = next(e["t1"] for e in SCHED["episodes"] if e["outcome"] == "exit")

MINOR = [[50, 53, 57], [46, 50, 53], [53, 57, 60], [48, 52, 55]]   # Dm Bb F C, one chord every 2 bars
MAJOR = [[50, 54, 57], [55, 59, 62], [52, 55, 59], [57, 61, 64]]   # D G Em A


def hz(m: float) -> float:
    return 440 * 2 ** ((m - 69) / 12)


def env(n: int, attack: float, decay: float) -> np.ndarray:
    t = np.arange(n) / SR
    return np.minimum(1, t / max(attack, 1e-4)) * np.exp(-t / decay)


def tone(f: float, dur: float, harmonics: int, attack: float, decay: float, detune: float = 0.0) -> np.ndarray:
    n = int(SR * dur)
    t = np.arange(n) / SR
    out = np.zeros(n)
    for d in ([-detune, detune] if detune else [0.0]):
        for h in range(1, harmonics + 1):
            out += np.sin(2 * np.pi * f * (1 + d) * h * t) / (h * h)
    return out * env(n, attack, decay)


def thump() -> np.ndarray:
    """A muted floor hit: a short falling sine plus a dull noise body."""
    n = int(SR * 0.22)
    t = np.arange(n) / SR
    f = 48 + 70 * np.exp(-t / 0.03)
    body = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.07)
    noise = np.convolve(rng.standard_normal(n), np.ones(60) / 60, mode="same") * np.exp(-t / 0.03) * 2.5
    return body + noise


def tick() -> np.ndarray:
    n = int(SR * 0.03)
    return np.diff(rng.standard_normal(n + 1)) * np.exp(-np.arange(n) / SR / 0.004) * 0.3


def place(track: np.ndarray, sound: np.ndarray, at: float, gain: float = 1.0) -> None:
    i = int(at * SR)
    j = min(N, i + len(sound))
    if 0 <= i < N:
        track[i:j] += sound[: j - i] * gain


def build() -> np.ndarray:
    pad, pluck, bass, fx = (np.zeros(N) for _ in range(4))
    bar = 4 * BEAT
    # Pad: two bars a chord, minor before the first exit, major after.
    segments = []
    for k, t in enumerate(np.arange(0, FIRST_EXIT, 2 * bar)):
        segments.append((t, min(t + 2 * bar, FIRST_EXIT), MINOR[k % 4]))
    for k, t in enumerate(np.arange(FIRST_EXIT, 25.5, 2 * bar)):
        segments.append((t, min(t + 2 * bar, 25.5), MAJOR[k % 4]))
    for t0, t1, chord in segments:
        for m in chord:
            place(pad, tone(hz(m - 12), t1 - t0 + 0.8, 5, 0.6, 4.0, detune=0.003), t0, 0.11)
    # Ostinato: eighth notes on the chord tones an octave up, quiet; brighter after the exit.
    b = 0
    while b * BEAT / 2 < 25.4:
        at = b * BEAT / 2
        major = at >= FIRST_EXIT
        chord = (MAJOR if major else MINOR)[int(at // (2 * bar)) % 4] if not major else MAJOR[int((at - FIRST_EXIT) // (2 * bar)) % 4]
        note = (chord + [chord[0] + 12])[b % 4] + 12
        place(pluck, tone(hz(note), 0.3, 3, 0.003, 0.09), at, 0.05 if not major else 0.08)
        if major and b % 2 == 0:
            place(bass, tone(hz(chord[0] - 24), BEAT, 4, 0.01, 0.25), at, 0.3)
        b += 1
    # Deaths: one thump each; softer when they come close together.
    last = -9.0
    for e in SCHED["episodes"]:
        if e["outcome"] == "lava":
            gap = e["t1"] - last
            place(fx, thump(), e["t1"] + 1 / 30, 0.55 if gap > 0.6 else 0.3)
            last = e["t1"]
    # Episode 3's dreams: a tick on each replayed update (10 after each of its 7 steps).
    e3 = SCHED["episodes"][2]
    dur = (e3["t1"] - e3["t0"]) / e3["steps"]
    for j in range(e3["steps"]):
        for m in range(10):
            place(fx, tick(), e3["t0"] + dur * (j + 0.5 + 0.045 * m) + 1 / 30, 0.5)
    # First exit: a low bloom.
    place(fx, tone(hz(38), 3.0, 4, 0.02, 1.2), FIRST_EXIT + 1 / 30, 0.45)
    place(fx, tone(hz(62), 2.0, 2, 0.01, 0.8), FIRST_EXIT + 1 / 30, 0.12)
    # Greedy path: one rising D-major note per step.
    scale = [62, 64, 66, 67, 69, 71, 73, 74]
    g0, g1 = SCHED["greedyT0"], SCHED["greedyT1"]
    for s in range(20):
        note = scale[s % 8] + 12 * (s // 8)
        place(fx, tone(hz(note), 0.5, 3, 0.003, 0.18), g0 + (g1 - g0) * s / 20 + 1 / 30, 0.09)
    # End card: D major held, the root low.
    for m in (38, 50, 54, 57):
        place(pad, tone(hz(m), 4.0, 4, 0.05, 2.2), 25.5, 0.12)
    mix = pad + pluck + bass + fx
    fade = np.ones(N)
    k2 = int(SR * 2.0)
    fade[-k2:] = np.linspace(1, 0, k2) ** 1.5
    fade[: int(SR * 0.02)] = np.linspace(0, 1, int(SR * 0.02))
    mix *= fade
    return mix / np.abs(mix).max() * 0.8


def write(x: np.ndarray, path: Path) -> None:
    d = int(SR * 0.007)
    left, right = x, np.concatenate([np.zeros(d), x[:-d]]) * 0.85 + x * 0.15
    pcm = (np.stack([left, right], 1) * 32767).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


if __name__ == "__main__":
    out = ROOT / "assets" / "bgm" / "raw.wav"
    write(build(), out)
    print("wrote", out, "first exit at", FIRST_EXIT)
