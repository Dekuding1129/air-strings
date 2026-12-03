"""Air Strings - pinching both hands places a string in the air; strum it.

Pinch the thumb and index finger of BOTH hands to stretch a glowing string.
Stretch to choose the note, then release: the string stays where you left it.
Sweep an open hand through it to pluck it. Every placed string keeps its note.

Controls:
    q / Esc   quit
    c         clear all placed strings
    u         remove the last placed string
    [ / ]     volume down / up
    m         mute / unmute
"""

from __future__ import annotations

import argparse
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import sounddevice as sd
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

WINDOW = "Air Strings"

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = Path(__file__).with_name("models") / "hand_landmarker.task"

# --- Tuning knobs -----------------------------------------------------------
PINCH_ON = 0.30   # thumb-index distance / hand size needed to START a pinch
PINCH_OFF = 0.45  # ...and to release it (hysteresis stops flickering)
SMOOTHING = 0.45  # 0 = raw and jittery, 1 = frozen. 0.3-0.6 feels good

BASE_MIDI = 48          # C3, the lowest note
NUM_STEPS = 16          # notes on the pentatonic ladder (C3 ... C6)
PENTATONIC = (0, 2, 4, 7, 9)
LENGTH_MIN = 0.18       # line length (fraction of frame diagonal) -> lowest
LENGTH_MAX = 0.72       # ...and -> highest

MAX_STRINGS = 12        # oldest strings disappear beyond this
STRUM_MIN_MOVE = 6      # px of finger movement needed before a strum counts
STRUM_COOLDOWN = 0.12   # s before the same string can be plucked again
STRING_SETTLE = 0.35    # s after placing before it can be strummed
STRUM_TRIM = 12         # px of each string end ignored when strumming

TONE_VOLUME = 0.9       # master volume, 0-1 (also settable with --volume)
PLUCK_VOICES = 8
PLUCK_TAU = 0.8         # s, pluck decay
RIPPLE_LIFE = 0.5       # s
BLUR_SIGMA = 4.0        # bloom softness (half resolution)

IDX_INDEX_TIP = 8
IDX_THUMB_TIP = 4
IDX_MIDDLE_MCP = 9

NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
FONT = cv2.FONT_HERSHEY_DUPLEX

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def _build_palette(size: int = 48) -> list[tuple[int, int, int]]:
    """Cool cyan at the low notes through electric pink at the high ones."""
    hsv = np.zeros((size, 1, 3), dtype=np.uint8)
    for i in range(size):
        hsv[i, 0] = (int(92 + 72 * i / (size - 1)), 235, 255)
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return [tuple(int(v) for v in bgr[i, 0]) for i in range(size)]


PALETTE = _build_palette()
_VIGNETTES: dict[tuple[int, int], np.ndarray] = {}


def note_color(position: float) -> tuple[int, int, int]:
    index = int(round(min(1.0, max(0.0, position)) * (len(PALETTE) - 1)))
    return PALETTE[index]


def lighten(color: tuple[int, int, int], amount: float = 0.55) -> tuple[int, int, int]:
    return tuple(int(c + (255 - c) * amount) for c in color)


def vignette(width: int, height: int) -> np.ndarray:
    """Cached dark-edge mask, so the neon strings stand out."""
    key = (width, height)
    mask = _VIGNETTES.get(key)
    if mask is None:
        x = np.linspace(-1.0, 1.0, width, dtype=np.float32)
        y = np.linspace(-1.0, 1.0, height, dtype=np.float32)
        xx, yy = np.meshgrid(x, y)
        falloff = np.clip(1.02 - 0.30 * (xx * xx + yy * yy), 0.48, 1.0)
        gray = (falloff * 255).astype(np.uint8)
        mask = cv2.merge([gray, gray, gray])
        _VIGNETTES[key] = mask
    return mask


def put_text(
    frame: np.ndarray, text: str, org: tuple[int, int], scale: float,
    color: tuple[int, int, int], thickness: int = 1, shadow: bool = True,
) -> None:
    if shadow:
        cv2.putText(frame, text, (org[0] + 1, org[1] + 1), FONT, scale,
                    (0, 0, 0), thickness + 1, cv2.LINE_AA)
    cv2.putText(frame, text, org, FONT, scale, color, thickness, cv2.LINE_AA)


def put_text_centered(
    frame: np.ndarray, text: str, center_x: float, y: int, scale: float,
    color: tuple[int, int, int], thickness: int = 1,
) -> None:
    (width, _), _ = cv2.getTextSize(text, FONT, scale, thickness)
    put_text(frame, text, (int(center_x - width / 2), y), scale, color, thickness)


def text_width(text: str, scale: float, thickness: int = 1) -> int:
    return cv2.getTextSize(text, FONT, scale, thickness)[0][0]


@dataclass
class HandState:
    pinching: bool = False
    smoothed: tuple[float, float] | None = None
    prev_tip: tuple[int, int] | None = None


@dataclass
class PlacedString:
    p1: tuple[int, int]
    p2: tuple[int, int]
    midi: int
    position: float
    born: float
    flash_at: float = 0.0


@dataclass
class Ripple:
    x: int
    y: int
    color: tuple[int, int, int]
    born: float


class _Pluck:
    __slots__ = ("freq", "phase", "env", "age")

    def __init__(self) -> None:
        self.freq = 440.0
        self.phase = 0.0
        self.env = 0.0
        self.age = 0.0


class Synth:
    """Sustained live-string voice plus a pool of plucked voices.

    Audio is rendered on a small Python thread and pushed with stream.write()
    instead of a PortAudio C callback: running numpy inside the callback
    crashed the interpreter on this machine.
    """

    BLOCKSIZE = 256

    def __init__(self, volume: float = TONE_VOLUME) -> None:
        self.volume = volume
        self.stream: sd.OutputStream | None = None
        self.thread: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.enabled = False
        self.muted = False
        self.sr = 44100

        self.live_freq = 440.0
        self.live_target_freq = 440.0
        self.live_gain = 0.0
        self.live_target_gain = 0.0
        self.live_phase = 0.0

        self.plucks = [_Pluck() for _ in range(PLUCK_VOICES)]

    def start(self) -> None:
        for samplerate in (44100, 48000):
            try:
                self.stream = sd.OutputStream(
                    samplerate=samplerate,
                    channels=1,
                    dtype="float32",
                    latency="low",
                )
                self.sr = samplerate
                self.stream.start()
                self.enabled = True
                break
            except Exception:
                self.stream = None
        if not self.enabled:
            print("Audio unavailable - running visuals only.", flush=True)
            return
        self.thread = threading.Thread(target=self._run, name="synth", daemon=True)
        self.thread.start()

    def _render(self, frames: int) -> np.ndarray:
        out = np.zeros(frames, dtype=np.float64)

        # Sustained live-string voice.
        coefficient = 1.0 - np.exp(-frames / (self.sr * 0.025))
        f0 = self.live_freq
        f1 = f0 + (self.live_target_freq - f0) * coefficient
        self.live_freq = f1
        freq_curve = np.linspace(f0, f1, frames, endpoint=False)

        gain_tau = 0.02 if self.live_target_gain > self.live_gain else 0.07
        gain_coefficient = 1.0 - np.exp(-frames / (self.sr * gain_tau))
        g0 = self.live_gain
        g1 = g0 + (self.live_target_gain - g0) * gain_coefficient
        self.live_gain = g1
        gain_curve = np.linspace(g0, g1, frames, endpoint=False)

        phases = self.live_phase + np.cumsum(2.0 * np.pi * freq_curve / self.sr)
        self.live_phase = float(phases[-1] % (2.0 * np.pi))
        out += (
            np.sin(phases) + 0.18 * np.sin(2.0 * phases) + 0.06 * np.sin(3.0 * phases)
        ) / 1.24 * gain_curve * 0.7

        # Plucked string voices.
        steps = np.arange(frames, dtype=np.float64) + 1.0
        elapsed = np.arange(frames, dtype=np.float64)
        for voice in self.plucks:
            if voice.env <= 1e-4:
                continue
            phases = voice.phase + 2.0 * np.pi * voice.freq / self.sr * steps
            voice.phase = float(phases[-1] % (2.0 * np.pi))
            ages = voice.age + elapsed
            attack = np.minimum(1.0, ages / (0.004 * self.sr))
            decay = voice.env * np.exp(-elapsed / (PLUCK_TAU * self.sr))
            voice.env *= float(np.exp(-frames / (PLUCK_TAU * self.sr)))
            voice.age += frames
            out += (
                np.sin(phases) + 0.35 * np.sin(2.0 * phases) + 0.12 * np.sin(3.0 * phases)
            ) / 1.47 * attack * decay

        if self.muted:
            out[:] = 0.0
        # Soft limiter: loud strums saturate gently instead of clipping.
        return np.tanh(out * self.volume * 1.2).astype(np.float32).reshape(-1, 1)

    def _run(self) -> None:
        assert self.stream is not None
        while not self.stop_event.is_set():
            block = self._render(self.BLOCKSIZE)
            try:
                self.stream.write(block)
            except Exception:
                break

    def hold(self, frequency: float) -> None:
        self.live_target_freq = frequency
        self.live_target_gain = 0.55

    def release(self) -> None:
        self.live_target_gain = 0.0

    def pluck(self, frequency: float) -> None:
        # Reuse the quietest voice so a burst of strums doesn't cut notes short.
        voice = min(self.plucks, key=lambda v: v.env)
        voice.freq = frequency
        voice.phase = 0.0
        voice.env = 1.0
        voice.age = 0

    def close(self) -> None:
        if not self.stream:
            return
        self.live_target_gain = 0.0
        time.sleep(0.12)
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=0.5)
        try:
            self.stream.stop()
            self.stream.close()
        except Exception:
            pass


def ensure_model() -> Path:
    """Download the hand landmark model on first run."""
    if MODEL_PATH.exists():
        return MODEL_PATH
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading hand tracking model (one time, ~8 MB)...", flush=True)
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}", flush=True)
    return MODEL_PATH


def draw_hand(frame: np.ndarray, landmarks, width: int, height: int) -> None:
    points = [(int(lm.x * width), int(lm.y * height)) for lm in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, points[a], points[b], (72, 104, 78), 1, cv2.LINE_AA)
    for point in points:
        cv2.circle(frame, point, 1, (150, 190, 160), -1, cv2.LINE_AA)


def hand_size(landmarks, width: int, height: int) -> float:
    """Wrist-to-middle-knuckle distance; normalises distance from the camera."""
    wx, wy = landmarks[0].x * width, landmarks[0].y * height
    mx, my = landmarks[IDX_MIDDLE_MCP].x * width, landmarks[IDX_MIDDLE_MCP].y * height
    return float(np.hypot(mx - wx, my - wy)) or 1.0


def pinch_point(landmarks, width: int, height: int) -> tuple[int, int]:
    """Midpoint between thumb and index fingertips (steadier than either one)."""
    tx, ty = landmarks[IDX_THUMB_TIP].x * width, landmarks[IDX_THUMB_TIP].y * height
    ix, iy = landmarks[IDX_INDEX_TIP].x * width, landmarks[IDX_INDEX_TIP].y * height
    return int((tx + ix) / 2), int((ty + iy) / 2)


def index_tip(landmarks, width: int, height: int) -> tuple[int, int]:
    return (
        int(landmarks[IDX_INDEX_TIP].x * width),
        int(landmarks[IDX_INDEX_TIP].y * height),
    )


def pinch_ratio(landmarks, width: int, height: int) -> float:
    tx, ty = landmarks[IDX_THUMB_TIP].x * width, landmarks[IDX_THUMB_TIP].y * height
    ix, iy = landmarks[IDX_INDEX_TIP].x * width, landmarks[IDX_INDEX_TIP].y * height
    return float(np.hypot(ix - tx, iy - ty)) / hand_size(landmarks, width, height)


def ladder_note(step: int) -> int:
    octave, degree = divmod(step, len(PENTATONIC))
    return BASE_MIDI + 12 * octave + PENTATONIC[degree]


def length_to_note(distance: float, diagonal: float) -> tuple[int, float]:
    """Map the string length to a pentatonic MIDI note and a 0-1 position."""
    t = (distance / diagonal - LENGTH_MIN) / (LENGTH_MAX - LENGTH_MIN)
    t = min(1.0, max(0.0, t))
    return ladder_note(round(t * (NUM_STEPS - 1))), t


def note_name(midi: int) -> str:
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


def note_frequency(midi: int) -> float:
    return 440.0 * 2.0 ** ((midi - 69) / 12.0)


def crossing_point(
    a: tuple[int, int], b: tuple[int, int],
    c: tuple[int, int], d: tuple[int, int], trim: int,
) -> tuple[int, int] | None:
    """Where finger path a->b crosses string c->d, ignoring the string ends."""
    dx, dy = d[0] - c[0], d[1] - c[1]
    length = float(np.hypot(dx, dy))
    if length <= 2 * trim + 2:
        return None
    ux, uy = dx / length, dy / length
    c = (c[0] + ux * trim, c[1] + uy * trim)
    d = (d[0] - ux * trim, d[1] - uy * trim)

    ex, ey = b[0] - a[0], b[1] - a[1]
    denom = ex * (d[1] - c[1]) - ey * (d[0] - c[0])
    if abs(denom) < 1e-9:
        return None
    t = ((c[0] - a[0]) * (d[1] - c[1]) - (c[1] - a[1]) * (d[0] - c[0])) / denom
    u = ((c[0] - a[0]) * ey - (c[1] - a[1]) * ex) / denom
    if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
        return int(a[0] + t * ex), int(a[1] + t * ey)
    return None


def string_style(
    string: PlacedString, now: float,
) -> tuple[tuple[int, int, int], float]:
    color = note_color(string.position)
    flash = max(0.0, 1.0 - (now - string.flash_at) / 0.3)
    if flash > 0:
        color = tuple(min(255, int(c + (255 - c) * flash)) for c in color)
    return color, flash


def queue_string(glow: np.ndarray, string: PlacedString, now: float) -> None:
    color, flash = string_style(string, now)
    thickness = 2 + int(2 * flash)
    cv2.line(glow, string.p1, string.p2, color, thickness, cv2.LINE_AA)
    cv2.circle(glow, string.p1, 3, color, -1, cv2.LINE_AA)
    cv2.circle(glow, string.p2, 3, color, -1, cv2.LINE_AA)


def draw_string_details(frame: np.ndarray, string: PlacedString, now: float) -> None:
    color, flash = string_style(string, now)
    core = lighten(color, 0.85 if flash > 0 else 0.55)
    cv2.line(frame, string.p1, string.p2, core, 1 + int(flash), cv2.LINE_AA)
    mid_x = (string.p1[0] + string.p2[0]) // 2
    mid_y = (string.p1[1] + string.p2[1]) // 2
    put_text_centered(frame, note_name(string.midi), mid_x, mid_y - 8,
                      0.42, lighten(color, 0.35), 1)


def queue_live(glow: np.ndarray, p1, p2, color: tuple[int, int, int]) -> None:
    cv2.line(glow, p1, p2, color, 3, cv2.LINE_AA)
    for point in (p1, p2):
        cv2.circle(glow, point, 4, color, -1, cv2.LINE_AA)


def draw_live_details(frame: np.ndarray, p1, p2, color, text: str) -> None:
    cv2.line(frame, p1, p2, lighten(color, 0.65), 2, cv2.LINE_AA)
    for point in (p1, p2):
        cv2.circle(frame, point, 5, color, -1, cv2.LINE_AA)
        cv2.circle(frame, point, 2, (255, 255, 255), -1, cv2.LINE_AA)
    mid_x = (p1[0] + p2[0]) // 2
    mid_y = (p1[1] + p2[1]) // 2 - 16
    put_text_centered(frame, text, mid_x, mid_y, 0.75, (245, 245, 245), 2)


def draw_ripples(
    glow: np.ndarray, frame: np.ndarray, ripples: list[Ripple], now: float,
) -> None:
    for ripple in list(ripples):
        age = now - ripple.born
        if age >= RIPPLE_LIFE:
            ripples.remove(ripple)
            continue
        t = age / RIPPLE_LIFE
        fade = (1.0 - t) ** 2
        radius = int(8 + 62 * t)
        ring = tuple(int(c * fade) for c in ripple.color)
        cv2.circle(glow, (ripple.x, ripple.y), radius, ring, 2, cv2.LINE_AA)
        cv2.circle(frame, (ripple.x, ripple.y), max(1, int(4 * (1 - t))),
                   (255, 255, 255), -1, cv2.LINE_AA)


def draw_ruler(frame: np.ndarray, width: int, height: int, position: float | None) -> None:
    """Slim gradient strip showing where the current length sits on the ladder."""
    x0, x1 = 90, width - 90
    y = height - 50
    span = max(1, x1 - x0)
    for x in range(x0, x1, 4):
        color = note_color((x - x0) / span)
        cv2.line(frame, (x, y), (x + 3, y), tuple(int(c * 0.5) for c in color), 2)
    for i in range(NUM_STEPS):
        x = int(x0 + span * i / (NUM_STEPS - 1))
        cv2.circle(frame, (x, y), 1, (140, 140, 140), -1, cv2.LINE_AA)

    put_text(frame, note_name(ladder_note(0)), (x0 - 34, y + 4),
             0.38, (150, 150, 150), 1)
    high = note_name(ladder_note(NUM_STEPS - 1))
    put_text(frame, high, (x1 + 8, y + 4), 0.38, (150, 150, 150), 1)

    if position is not None:
        color = note_color(position)
        x = int(x0 + span * position)
        cv2.circle(frame, (x, y), 8, tuple(int(c * 0.55) for c in color), -1, cv2.LINE_AA)
        cv2.circle(frame, (x, y), 4, (255, 255, 255), -1, cv2.LINE_AA)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Play an air harp with two hands.")
    parser.add_argument(
        "--camera", type=int, default=None,
        help="force a camera index (default: auto-detect)",
    )
    parser.add_argument("--width", type=int, default=1280, help="capture width")
    parser.add_argument("--height", type=int, default=720, help="capture height")
    parser.add_argument("--no-mirror", action="store_true", help="do not mirror the image")
    parser.add_argument("--volume", type=float, default=TONE_VOLUME,
                        help="master volume 0-1 (default %.1f)" % TONE_VOLUME)
    parser.add_argument("--debug", action="store_true", help="log per-frame progress")
    return parser.parse_args()


def open_camera(index: int) -> cv2.VideoCapture | None:
    """Open a camera, preferring DirectShow on Windows."""
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():  # fall back to the default backend
        cap.release()
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        cap.release()
        return None
    return cap


def find_camera(max_index: int = 4) -> int | None:
    """Pick the first camera that actually produces a picture.

    Virtual cameras (Iriun, OBS, ...) also show up as indexes but often return
    black frames, so probe a few and skip the dark ones.
    """
    print("Looking for a camera...", flush=True)
    best_index: int | None = None
    best_brightness = 4.0
    for index in range(max_index):
        cap = open_camera(index)
        if cap is None:
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        brightnesses = []
        for _ in range(8):
            ok, frame = cap.read()
            if ok and frame is not None:
                brightnesses.append(float(frame.mean()))
        cap.release()
        if not brightnesses:
            print(f"  camera {index}: opened but no frames", flush=True)
            continue
        brightness = sum(brightnesses[-4:]) / len(brightnesses[-4:])
        print(f"  camera {index}: brightness {brightness:.1f}", flush=True)
        if brightness > best_brightness:
            best_index, best_brightness = index, brightness
    return best_index


def main() -> None:
    args = parse_args()
    ensure_model()

    if args.camera is None:
        index = find_camera()
        if index is None:
            raise SystemExit(
                "No working camera found. Close any app using it, or force one "
                "with --camera N."
            )
        print(f"Using camera index {index}.", flush=True)
    else:
        index = args.camera

    cap = open_camera(index)
    if cap is None:
        raise SystemExit(
            f"Could not open camera {index}. Close any app using it, "
            "or try another index with --camera N."
        )
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    landmarker = vision.HandLandmarker.create_from_options(options)

    synth = Synth(volume=max(0.0, min(1.0, args.volume)))
    synth.start()

    states: dict[str, HandState] = {}
    strings: list[PlacedString] = []
    ripples: list[Ripple] = []
    live_p1: tuple[int, int] | None = None
    live_p2: tuple[int, int] | None = None
    live_midi: int | None = None
    live_since = 0.0
    was_both_pinching = False
    last_position: float | None = None
    muted = False
    status = ""
    status_until = 0.0
    last_time = time.perf_counter()
    fps = 0.0
    timestamp_ms = 0
    frame_count = 0
    failures = 0
    strums_this_frame = 0

    print("Air Strings running. Pinch both hands to place a string, then strum.",
          flush=True)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                failures += 1
                if failures == 1:
                    print("Camera stopped sending frames; reconnecting...", flush=True)
                if failures % 20 == 0:
                    cap.release()
                    reconnected = open_camera(index)
                    if reconnected is not None:
                        reconnected.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
                        reconnected.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
                        cap = reconnected
                        print("Camera reconnected.", flush=True)
                if failures > 200:
                    print("Camera unavailable - exiting.", flush=True)
                    break
                time.sleep(0.05)
                cv2.waitKey(1)
                continue
            failures = 0

            if not args.no_mirror:
                frame = cv2.flip(frame, 1)

            now = time.perf_counter()
            height, width = frame.shape[:2]
            frame = cv2.multiply(frame, vignette(width, height), scale=1.0 / 255.0)
            diagonal = float(np.hypot(width, height))

            rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            # VIDEO mode wants strictly increasing millisecond timestamps.
            timestamp_ms = max(timestamp_ms + 1, int(now * 1000))
            result = landmarker.detect_for_video(image, timestamp_ms)

            active: list[tuple[tuple[int, int], bool]] = []
            seen: set[str] = set()
            strums_this_frame = 0

            for hand_index, landmarks in enumerate(result.hand_landmarks):
                try:
                    label = result.handedness[hand_index][0].category_name
                except (IndexError, AttributeError):
                    label = ""
                key = label or f"hand{hand_index}"
                if key in seen:  # duplicate label, keep them separate
                    key = f"{key}-{hand_index}"
                seen.add(key)

                state = states.setdefault(key, HandState())
                draw_hand(frame, landmarks, width, height)

                raw = pinch_point(landmarks, width, height)
                if state.smoothed is None:
                    state.smoothed = (float(raw[0]), float(raw[1]))
                else:
                    sx, sy = state.smoothed
                    state.smoothed = (
                        sx + SMOOTHING * (raw[0] - sx),
                        sy + SMOOTHING * (raw[1] - sy),
                    )
                point = (int(state.smoothed[0]), int(state.smoothed[1]))

                ratio = pinch_ratio(landmarks, width, height)
                if not state.pinching and ratio < PINCH_ON:
                    state.pinching = True
                elif state.pinching and ratio > PINCH_OFF:
                    state.pinching = False

                # Open-hand fingertips strum the placed strings.
                tip = index_tip(landmarks, width, height)
                if state.prev_tip is not None and not state.pinching:
                    if np.hypot(tip[0] - state.prev_tip[0],
                                tip[1] - state.prev_tip[1]) >= STRUM_MIN_MOVE:
                        for string in strings:
                            if now - string.flash_at < STRUM_COOLDOWN:
                                continue
                            if now - string.born < STRING_SETTLE:
                                continue
                            hit = crossing_point(state.prev_tip, tip,
                                                 string.p1, string.p2, STRUM_TRIM)
                            if hit is not None:
                                synth.pluck(note_frequency(string.midi))
                                string.flash_at = now
                                ripples.append(Ripple(
                                    hit[0], hit[1],
                                    note_color(string.position), now,
                                ))
                                strums_this_frame += 1
                state.prev_tip = tip

                active.append((point, state.pinching))

            for key in list(states):
                if key not in seen:
                    del states[key]

            both_pinching = len(active) >= 2 and all(p for _, p in active[:2])
            live_color: tuple[int, int, int] | None = None

            if both_pinching:
                if not was_both_pinching:
                    live_since = now
                (p1, _), (p2, _) = active[0], active[1]
                distance = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
                midi, position = length_to_note(distance, diagonal)
                live_p1, live_p2, live_midi = p1, p2, midi
                last_position = position
                live_color = note_color(position)
                synth.hold(note_frequency(midi))
            else:
                synth.release()
                if (
                    was_both_pinching
                    and live_p1 and live_p2
                    and live_midi is not None
                    and now - live_since >= 0.25
                ):
                    strings.append(PlacedString(
                        p1=live_p1, p2=live_p2, midi=live_midi,
                        position=last_position or 0.0, born=now,
                    ))
                    if len(strings) > MAX_STRINGS:
                        strings.pop(0)
                live_p1 = live_p2 = live_midi = None

            was_both_pinching = both_pinching

            # --- Bloom pass -------------------------------------------------
            glow = np.zeros_like(frame)
            for string in strings:
                queue_string(glow, string, now)
            if both_pinching and live_p1 and live_p2 and live_color:
                queue_live(glow, live_p1, live_p2, live_color)
            draw_ripples(glow, frame, ripples, now)
            if strings or both_pinching or ripples:
                small = cv2.resize(glow, (width // 2, height // 2),
                                   interpolation=cv2.INTER_AREA)
                small = cv2.GaussianBlur(small, (0, 0), BLUR_SIGMA)
                bloom = cv2.resize(small, (width, height),
                                   interpolation=cv2.INTER_LINEAR)
                frame = cv2.add(frame, bloom)

            # --- Crisp details ---------------------------------------------
            for string in strings:
                draw_string_details(frame, string, now)
            if both_pinching and live_p1 and live_p2 and live_color and live_midi is not None:
                text = f"{note_name(live_midi)}   {note_frequency(live_midi):.0f} Hz"
                draw_live_details(frame, live_p1, live_p2, live_color, text)

            for point, pinching in active:
                ring = (120, 255, 150) if pinching else (215, 215, 215)
                cv2.circle(frame, point, 7, ring, 1, cv2.LINE_AA)

            draw_ruler(frame, width, height, last_position)

            # --- HUD --------------------------------------------------------
            if both_pinching:
                cv2.circle(frame, (26, 34), 5, (120, 255, 150), -1, cv2.LINE_AA)
                put_text(frame, "STRETCHING", (40, 41), 0.62, (215, 255, 225), 1)
            elif strings:
                put_text(frame, "strum with an open hand", (22, 41),
                         0.6, (225, 225, 225), 1)
            else:
                put_text(frame, "pinch both hands to place a string", (22, 41),
                         0.6, (205, 205, 205), 1)

            stats = f"strings {len(strings)}   {fps:.0f} fps"
            put_text(frame, stats, (width - text_width(stats, 0.44) - 22, 30),
                     0.44, (165, 165, 165), 1)

            if muted:
                put_text(frame, "MUTED", (width - text_width("MUTED", 0.5) - 22, 56),
                         0.5, (140, 190, 255), 1)
            if not synth.enabled:
                put_text(frame, "no audio device",
                         (width - text_width("no audio device", 0.42) - 22, 56),
                         0.42, (140, 190, 255), 1)

            controls = "c clear    u undo    [ ] volume    m mute    q quit"
            put_text_centered(frame, controls, width / 2, height - 12,
                              0.42, (150, 150, 150), 1)

            if status and now < status_until:
                put_text_centered(frame, status, width / 2, 88, 0.6,
                                  (150, 220, 245), 1)

            cv2.imshow(WINDOW, frame)

            if args.debug and frame_count % 30 == 0:
                print(
                    f"[{frame_count}] hands={len(active)} pinch={both_pinching} "
                    f"strings={len(strings)} strums={strums_this_frame} fps~{fps:.0f}",
                    flush=True,
                )
            frame_count += 1

            fps = 0.9 * fps + 0.1 * (1.0 / max(time.perf_counter() - last_time, 1e-6))
            last_time = time.perf_counter()

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("c"):
                strings.clear()
                ripples.clear()
                status = "strings cleared"
                status_until = now + 1.5
            elif key == ord("u"):
                if strings:
                    strings.pop()
                status = "removed last string"
                status_until = now + 1.5
            elif key == ord("m"):
                muted = not muted
                synth.muted = muted
                status = "muted" if muted else "sound on"
                status_until = now + 1.5
            elif key in (ord("["), ord("]")):
                step = -0.1 if key == ord("[") else 0.1
                synth.volume = max(0.0, min(1.0, round(synth.volume + step, 1)))
                status = f"volume {synth.volume:.0%}"
                status_until = now + 1.5

            try:
                visible = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE)
            except cv2.error:
                visible = 0.0
            if visible < 1:
                print("Window closed.", flush=True)
                break
    finally:
        synth.close()
        landmarker.close()
        cap.release()
        cv2.destroyAllWindows()

    print("Air Strings stopped.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        report = traceback.format_exc()
        print(report, flush=True)
        try:
            Path(__file__).with_name("crash.log").write_text(report, encoding="utf-8")
        except OSError:
            pass
        raise
