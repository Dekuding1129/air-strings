# Air Strings

Build an invisible harp in the air. Pinch the thumb and index finger of
**both** hands to stretch a glowing string between them — stretch to choose the
note, then release. The string **stays where you left it**, and sweeping an
open hand through it plucks that note. Place several strings and strum them.

**Live demo:** <https://dekuding1129.github.io/air-strings/> — open it in
Chrome/Edge and allow the camera.

Built with Python, OpenCV, MediaPipe's Hand Landmarker (two hands) and
`sounddevice` for the synth.

## Run it

Double-click **`run.bat`**, or from this folder:

```powershell
.\.venv\Scripts\python.exe main.py
```

First run downloads the hand model (~8 MB) into `models/`. The camera window
opens after that.

### Controls

| Input | Action |
| --- | --- |
| pinch both hands | stretch a live string, hear its note |
| stretch / close hands | pitch goes up / down |
| release the pinch | string is placed where it is |
| sweep an open hand through a string | pluck it |
| `c` | clear all strings |
| `u` | remove the last placed string |
| `[` / `]` | volume down / up |
| `m` | mute / unmute |
| `q` / `Esc` | quit |

### Options

```powershell
.\.venv\Scripts\python.exe main.py --volume 0.6 --camera 1 --width 640 --height 480 --no-mirror
```

`--volume` sets the master level from 0 to 1 (default 0.9). You can also press
`[` and `]` while it runs.

By default the app probes cameras `0-3` and picks the first one that returns
bright frames, so virtual cameras (Iriun, OBS) that output black don't get in
the way. Pass `--camera N` to force a specific one. Add `--debug` to log
per-frame progress.

## Web version

There is a browser edition that needs no Python: `web/`. Start it with:

```powershell
.\serve_web.bat
```

That serves `web/` on <http://localhost:8000> and opens Chrome. (Or run
`python -m http.server 8000 --directory web` yourself.) Click **Enable camera
& sound**, allow the camera, and play. Camera access requires `localhost` or
HTTPS.

In VS Code, press **Ctrl+Shift+B** to run the *Air Strings: serve web* task,
then open <http://localhost:8000> (or press F5 with the *Air Strings (Chrome)*
configuration). Stop the server with Ctrl+C in that task's terminal.

The web version has the same instrument: two-hand pinch to stretch, release to
place, open-hand strum, neon bloom, ripples, volume keys and a gradient ruler.
Hand tracking runs via MediaPipe Tasks Vision (loaded from jsDelivr), audio via
the Web Audio API, and the model is bundled at `web/models/`.

To put it online, upload the contents of `web/` to any static host (Netlify,
Vercel, GitHub Pages, Cloudflare Pages). It is plain HTML/CSS/JS + one model
file; HTTPS is required for the camera.

## How it works

1. The webcam frame goes to MediaPipe's `HandLandmarker` with `num_hands=2`.
2. For each hand, the thumb-tip (4) to index-tip (8) distance is divided by the
   wrist-to-middle-knuckle distance (0 to 9). That ratio is ~1 when open and
   ~0 when pinched, so it works at any distance from the camera.
3. With **both** hands pinching (hysteresis on each hand), a live string runs
   between the two pinch points and a sustained tone plays.
4. Line length as a fraction of the frame diagonal maps onto a 16-note
   C-major pentatonic ladder from C3 to C6, so any position sounds musical.
5. Releasing the pinch commits the string at its last position and note. It
   stays on screen (up to 12 strings; the oldest goes away).
6. Strumming: each open-hand index fingertip keeps a previous position. If the
   segment it travelled this frame crosses a placed string, that string is
   plucked with a decaying voice. Endpoints are ignored so releasing a string
   doesn't pluck it, and there is a short cooldown per string.
7. The synth has one sustained voice for the live string plus 8 pluck voices,
   so fast strums overlap and ring out.

## Tuning

All knobs are near the top of `main.py`:

| Constant | Meaning |
| --- | --- |
| `PINCH_ON` | lower = easier to start a pinch |
| `PINCH_OFF` | must be higher than `PINCH_ON`; lower = pinch ends sooner |
| `SMOOTHING` | 0 = raw/jittery, 1 = laggy; 0.3-0.6 feels best |
| `BASE_MIDI` / `NUM_STEPS` | note range (48 = C3, 16 steps = C3 to C6) |
| `LENGTH_MIN` / `LENGTH_MAX` | line length (fraction of diagonal) for lowest/highest note |
| `MAX_STRINGS` | how many placed strings stay on screen |
| `STRUM_MIN_MOVE` | fingertip travel (px) before a strum can register |
| `STRUM_TRIM` | px of each string end ignored (prevents accidental plucks) |
| `TONE_VOLUME` | synth volume, 0-1 |

If low/high notes feel out of reach, widen `LENGTH_MIN`/`LENGTH_MAX` (e.g.
`0.12` to `0.80`). If strums feel too easy or too hard, adjust
`STRUM_MIN_MOVE`.

## Troubleshooting

- **"No working camera found"** - another app (Teams, Zoom, OBS) is using the
  webcam, or only a disconnected virtual camera exists. Close other apps, or
  force one with `--camera N`.
- **Black camera window** - you're seeing a virtual camera. Check the console
  for the brightness list and force the right one with `--camera N`.
- **Pinches don't register** - raise `PINCH_ON` a little (e.g. 0.35) and keep
  both hands fully in frame.
- **Strum doesn't sound** - sweep the *index finger* fully through the line;
  very small wiggles near an end are ignored on purpose.
- **No sound** - check the Windows output device, press `m` to make sure you're
  not muted, and watch for "no audio device" on screen.
- **Too quiet** - press `]` a few times (max 100%), or start with
  `--volume 1.0`. Also check the Windows speaker volume — the app only controls
  its own master level.
- **Low FPS** - try `--width 640 --height 480`; MediaPipe runs on CPU.

## Files

```
air-draw/
  main.py            # the Python desktop instrument
  run.bat            # double-click launcher (desktop)
  serve_web.bat      # local web server + browser
  requirements.txt
  smoke_test.py      # checks camera + model + tracking pipeline
  models/            # hand_landmarker.task (desktop)
  web/               # browser edition
    index.html
    style.css
    app.js
    models/          # hand_landmarker.task (web)
```

Python 3.12 is used because MediaPipe does not publish wheels for Python 3.14
yet. The `.venv` folder is self-contained.
