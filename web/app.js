// Air Strings - browser edition.
// Two-hand pinch creates a string; release keeps it; strum with an open hand.
// MediaPipe Tasks Vision handles tracking, Web Audio synthesises the notes.

import {
  FilesetResolver,
  HandLandmarker,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/vision_bundle.mjs";

const TASKS_VISION_VERSION = "1.2.3";
const WASM_PATH = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${TASKS_VISION_VERSION}/wasm`;
const MODEL_PATH = "models/hand_landmarker.task";

// --- Tuning (mirrors main.py) ----------------------------------------------
const PINCH_ON = 0.30;
const PINCH_OFF = 0.45;
const SMOOTHING = 0.45;

const BASE_MIDI = 48;
const NUM_STEPS = 16;
const PENTATONIC = [0, 2, 4, 7, 9];
const LENGTH_MIN = 0.18;
const LENGTH_MAX = 0.72;

const MAX_STRINGS = 12;
const STRUM_MIN_MOVE = 6;
const STRUM_COOLDOWN = 0.12;
const STRING_SETTLE = 0.35;
const STRUM_TRIM = 12;
const RIPPLE_LIFE = 0.5;

const NOTE_NAMES = [
  "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
];

const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

// --- DOM --------------------------------------------------------------------
const stage = document.getElementById("stage");
const video = document.getElementById("camera");
const canvas = document.getElementById("scene");
const ctx = canvas.getContext("2d");
const overlay = document.getElementById("overlay");
const startButton = document.getElementById("start");
const errorEl = document.getElementById("error");
const loadingEl = document.getElementById("loading");
const loadingText = document.getElementById("loadingText");
const statusEl = document.getElementById("status");
const statusText = document.getElementById("statusText");
const statsEl = document.getElementById("stats");
const toastEl = document.getElementById("toast");
const mutedEl = document.getElementById("muted");
const audioEl = document.getElementById("audio");
const cameraPicker = document.getElementById("cameraPicker");

// --- Audio ------------------------------------------------------------------
class Synth {
  constructor() {
    this.ctx = null;
    this.master = null;
    this.liveGain = null;
    this.liveOscillators = [];
    this.volume = 0.9;
    this.muted = false;
  }

  async init() {
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    if (!AudioContextClass) throw new Error("Web Audio is not supported");
    this.ctx = new AudioContextClass({ latencyHint: "interactive" });
    // Browsers can keep this suspended until a real gesture. Try now, and
    // retry from the global pointer/key listener if it stays asleep.
    try {
      await this.ctx.resume();
    } catch (_) {
      /* unlocked on the next tap or key press */
    }

    const limiter = this.ctx.createDynamicsCompressor();
    limiter.threshold.value = -14;
    limiter.knee.value = 20;
    limiter.ratio.value = 5;
    limiter.attack.value = 0.003;
    limiter.release.value = 0.22;

    this.master = this.ctx.createGain();
    this.master.gain.value = this.muted ? 0 : this.volume;
    this.master.connect(limiter).connect(this.ctx.destination);

    this.liveGain = this.ctx.createGain();
    this.liveGain.gain.value = 0;
    this.liveGain.connect(this.master);

    for (const [multiple, level] of [[1, 1], [2, 0.18], [3, 0.06]]) {
      const osc = this.ctx.createOscillator();
      osc.type = "sine";
      osc.frequency.value = 220 * multiple;
      const gain = this.ctx.createGain();
      gain.gain.value = level;
      osc.connect(gain).connect(this.liveGain);
      osc.start();
      this.liveOscillators.push({ osc, multiple });
    }
    this.enabled = true;
  }

  resume() {
    if (this.ctx && this.ctx.state !== "running") {
      this.ctx.resume().catch(() => {});
    }
  }

  hold(frequency) {
    if (!this.ctx) return;
    const t = this.ctx.currentTime;
    for (const { osc, multiple } of this.liveOscillators) {
      osc.frequency.setTargetAtTime(frequency * multiple, t, 0.02);
    }
    this.liveGain.gain.setTargetAtTime(
      this.muted ? 0 : 0.16, t, 0.02,
    );
  }

  release() {
    if (!this.ctx) return;
    this.liveGain.gain.setTargetAtTime(0, this.ctx.currentTime, 0.05);
  }

  pluck(frequency) {
    if (!this.ctx || this.muted) return;
    const t = this.ctx.currentTime;
    const envelope = this.ctx.createGain();
    envelope.gain.setValueAtTime(0.0001, t);
    envelope.gain.linearRampToValueAtTime(0.4, t + 0.006);
    envelope.gain.exponentialRampToValueAtTime(0.0001, t + 1.1);
    envelope.connect(this.master);

    let first = null;
    for (const [multiple, level] of [[1, 1], [2, 0.35], [3, 0.12]]) {
      const osc = this.ctx.createOscillator();
      osc.type = "sine";
      osc.frequency.value = frequency * multiple;
      const gain = this.ctx.createGain();
      gain.gain.value = level;
      osc.connect(gain).connect(envelope);
      osc.start(t);
      osc.stop(t + 1.2);
      if (!first) first = osc;
    }
    if (first) {
      first.onended = () => {
        try {
          envelope.disconnect();
        } catch (_) {
          /* already gone */
        }
      };
    }
  }

  setVolume(value) {
    this.volume = value;
    if (this.master) {
      this.master.gain.setTargetAtTime(
        this.muted ? 0 : value, this.ctx.currentTime, 0.02,
      );
    }
  }

  setMuted(muted) {
    this.muted = muted;
    if (this.master) {
      this.master.gain.setTargetAtTime(
        muted ? 0 : this.volume, this.ctx.currentTime, 0.02,
      );
    }
    if (muted) this.release();
  }
}

// --- Helpers ----------------------------------------------------------------
function dist(a, b) {
  return Math.hypot(b[0] - a[0], b[1] - a[1]);
}

function midpoint(a, b) {
  return [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
}

function ladderNote(step) {
  const octave = Math.floor(step / PENTATONIC.length);
  const degree = step % PENTATONIC.length;
  return BASE_MIDI + 12 * octave + PENTATONIC[degree];
}

function noteName(midi) {
  return `${NOTE_NAMES[((midi % 12) + 12) % 12]}${Math.floor(midi / 12) - 1}`;
}

function noteFrequency(midi) {
  return 440 * 2 ** ((midi - 69) / 12);
}

function hueFor(position) {
  return 184 + 144 * Math.min(1, Math.max(0, position));
}

function lengthToNote(distance, diagonal) {
  let t = (distance / diagonal - LENGTH_MIN) / (LENGTH_MAX - LENGTH_MIN);
  t = Math.min(1, Math.max(0, t));
  return {
    midi: ladderNote(Math.round(t * (NUM_STEPS - 1))),
    position: t,
  };
}

function crossingPoint(a, b, c, d, trim) {
  // Where finger path a->b crosses string c->d (string ends ignored).
  const dx = d[0] - c[0];
  const dy = d[1] - c[1];
  const length = Math.hypot(dx, dy);
  if (length <= 2 * trim + 2) return null;
  const ux = dx / length;
  const uy = dy / length;
  const c1 = [c[0] + ux * trim, c[1] + uy * trim];
  const d1 = [d[0] - ux * trim, d[1] - uy * trim];

  const ex = b[0] - a[0];
  const ey = b[1] - a[1];
  const denom = ex * (d1[1] - c1[1]) - ey * (d1[0] - c1[0]);
  if (Math.abs(denom) < 1e-9) return null;

  const t = ((c1[0] - a[0]) * (d1[1] - c1[1]) - (c1[1] - a[1]) * (d1[0] - c1[0])) / denom;
  const u = ((c1[0] - a[0]) * ey - (c1[1] - a[1]) * ex) / denom;
  if (t < 0 || t > 1 || u < 0 || u > 1) return null;
  return [a[0] + t * ex, a[1] + t * ey];
}

// --- State ------------------------------------------------------------------
const state = {
  handStates: new Map(),
  handsPts: [],
  active: [],
  strings: [],
  ripples: [],
  live: null,
  liveSince: 0,
  wasBothPinching: false,
  bothPinching: false,
  lastPosition: null,
  volume: 0.9,
  muted: false,
};

const synth = new Synth();

function unlockAudio() {
  synth.resume();
}
window.addEventListener("pointerdown", unlockAudio);
window.addEventListener("keydown", unlockAudio);

let landmarker = null;
let running = false;
let lastVideoTime = -1;
let lastFrameTime = performance.now();
let lastStatsAt = 0;
let fps = 0;

// --- Detection update -------------------------------------------------------
function updateHands(result, t) {
  const width = canvas.width;
  const height = canvas.height;
  const diagonal = Math.hypot(width, height);

  const handLandmarks = result.landmarks || result.handLandmarks || [];
  const handednesses = result.handednesses || result.handedness || [];
  const active = [];
  const seen = new Set();
  const handsPts = [];

  for (let i = 0; i < handLandmarks.length; i++) {
    const landmarks = handLandmarks[i];
    // Mirror x so the on-screen hand matches the mirrored video.
    const pts = landmarks.map((lm) => [(1 - lm.x) * width, lm.y * height]);
    handsPts.push(pts);

    let label =
      (handednesses[i] && handednesses[i][0] &&
        handednesses[i][0].categoryName) ||
      `hand${i}`;
    if (seen.has(label)) label = `${label}-${i}`;
    seen.add(label);

    let hand = state.handStates.get(label);
    if (!hand) {
      hand = { pinching: false, smooth: null, prevTip: null };
      state.handStates.set(label, hand);
    }

    const raw = midpoint(pts[4], pts[8]);
    if (!hand.smooth) {
      hand.smooth = raw;
    } else {
      hand.smooth = [
        hand.smooth[0] + SMOOTHING * (raw[0] - hand.smooth[0]),
        hand.smooth[1] + SMOOTHING * (raw[1] - hand.smooth[1]),
      ];
    }
    const point = [Math.round(hand.smooth[0]), Math.round(hand.smooth[1])];

    const handSize = dist(pts[0], pts[9]) || 1;
    const ratio = dist(pts[4], pts[8]) / handSize;
    if (!hand.pinching && ratio < PINCH_ON) hand.pinching = true;
    else if (hand.pinching && ratio > PINCH_OFF) hand.pinching = false;

    // An open hand strums placed strings as its index fingertip sweeps them.
    const tip = pts[8];
    if (
      hand.prevTip &&
      !hand.pinching &&
      dist(tip, hand.prevTip) >= STRUM_MIN_MOVE
    ) {
      for (const string of state.strings) {
        if (t - string.flashAt < STRUM_COOLDOWN) continue;
        if (t - string.born < STRING_SETTLE) continue;
        const hit = crossingPoint(
          hand.prevTip, tip, string.p1, string.p2, STRUM_TRIM,
        );
        if (hit) {
          synth.pluck(noteFrequency(string.midi));
          string.flashAt = t;
          state.ripples.push({
            x: hit[0], y: hit[1], hue: string.hue, born: t,
          });
        }
      }
    }
    hand.prevTip = tip;

    active.push({ point, pinching: hand.pinching });
  }

  for (const key of Array.from(state.handStates.keys())) {
    if (!seen.has(key)) state.handStates.delete(key);
  }

  state.handsPts = handsPts;
  state.active = active;

  const both =
    active.length >= 2 && active[0].pinching && active[1].pinching;
  state.bothPinching = both;

  if (both) {
    if (!state.wasBothPinching) state.liveSince = t;
    const p1 = active[0].point;
    const p2 = active[1].point;
    const { midi, position } = lengthToNote(dist(p1, p2), diagonal);
    state.live = { p1, p2, midi, position, hue: hueFor(position) };
    state.lastPosition = position;
    synth.hold(noteFrequency(midi));
  } else {
    synth.release();
    if (
      state.wasBothPinching &&
      state.live &&
      t - state.liveSince >= 0.25
    ) {
      const live = state.live;
      state.strings.push({
        p1: live.p1,
        p2: live.p2,
        midi: live.midi,
        position: live.position,
        hue: live.hue,
        born: t,
        flashAt: -1,
      });
      if (state.strings.length > MAX_STRINGS) state.strings.shift();
    }
    state.live = null;
  }

  state.wasBothPinching = both;
}

// --- Drawing ----------------------------------------------------------------
function drawLabel(text, x, y, size, color, weight = 600) {
  ctx.save();
  ctx.font = `${weight} ${size}px "Segoe UI", system-ui, sans-serif`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillStyle = "rgba(0, 0, 0, 0.62)";
  ctx.fillText(text, x + 1, y + 1);
  ctx.fillStyle = color;
  ctx.fillText(text, x, y);
  ctx.restore();
}

function drawHands() {
  ctx.save();
  ctx.strokeStyle = "rgba(140, 205, 175, 0.28)";
  ctx.fillStyle = "rgba(190, 232, 208, 0.55)";
  ctx.lineWidth = 1.4;
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  for (const pts of state.handsPts) {
    for (const [a, b] of HAND_CONNECTIONS) {
      ctx.beginPath();
      ctx.moveTo(pts[a][0], pts[a][1]);
      ctx.lineTo(pts[b][0], pts[b][1]);
      ctx.stroke();
    }
    for (const p of pts) {
      ctx.beginPath();
      ctx.arc(p[0], p[1], 1.6, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  ctx.restore();
}

function drawStrings(t) {
  ctx.save();
  ctx.lineCap = "round";

  for (const string of state.strings) {
    const flash = Math.max(0, 1 - (t - string.flashAt) / 0.3);
    const color = `hsl(${string.hue}, 90%, ${58 + 18 * flash}%)`;
    const core = `hsl(${string.hue}, 100%, ${80 + 12 * flash}%)`;

    ctx.save();
    ctx.shadowColor = color;
    ctx.shadowBlur = 16;
    ctx.strokeStyle = color;
    ctx.lineWidth = 2 + 2 * flash;
    ctx.beginPath();
    ctx.moveTo(string.p1[0], string.p1[1]);
    ctx.lineTo(string.p2[0], string.p2[1]);
    ctx.stroke();

    ctx.shadowBlur = 0;
    ctx.strokeStyle = core;
    ctx.lineWidth = 1 + flash;
    ctx.beginPath();
    ctx.moveTo(string.p1[0], string.p1[1]);
    ctx.lineTo(string.p2[0], string.p2[1]);
    ctx.stroke();

    ctx.fillStyle = color;
    ctx.shadowColor = color;
    ctx.shadowBlur = 10;
    for (const p of [string.p1, string.p2]) {
      ctx.beginPath();
      ctx.arc(p[0], p[1], 2.6, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();

    const midX = (string.p1[0] + string.p2[0]) / 2;
    const midY = (string.p1[1] + string.p2[1]) / 2;
    drawLabel(
      noteName(string.midi), midX, midY - 11, 13,
      `hsla(${string.hue}, 85%, 82%, 0.9)`,
    );
  }

  if (state.live) {
    const { p1, p2, hue, midi } = state.live;
    const color = `hsl(${hue}, 92%, 62%)`;
    const core = `hsl(${hue}, 100%, 84%)`;

    ctx.save();
    ctx.strokeStyle = color;
    ctx.shadowColor = color;
    ctx.shadowBlur = 26;
    ctx.lineWidth = 3.5;
    ctx.beginPath();
    ctx.moveTo(p1[0], p1[1]);
    ctx.lineTo(p2[0], p2[1]);
    ctx.stroke();

    ctx.shadowBlur = 0;
    ctx.strokeStyle = core;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(p1[0], p1[1]);
    ctx.lineTo(p2[0], p2[1]);
    ctx.stroke();

    for (const p of [p1, p2]) {
      ctx.fillStyle = color;
      ctx.shadowColor = color;
      ctx.shadowBlur = 18;
      ctx.beginPath();
      ctx.arc(p[0], p[1], 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.shadowBlur = 0;
      ctx.fillStyle = "#ffffff";
      ctx.beginPath();
      ctx.arc(p[0], p[1], 1.8, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();

    const text = `${noteName(midi)}   ${noteFrequency(midi).toFixed(0)} Hz`;
    const midX = (p1[0] + p2[0]) / 2;
    const midY = (p1[1] + p2[1]) / 2 - 26;
    drawLabel(
      text,
      Math.min(canvas.width - 90, Math.max(90, midX)),
      Math.max(34, midY),
      25,
      "rgba(248, 246, 255, 0.96)",
      650,
    );
  }

  ctx.restore();
}

function drawRipples(t) {
  ctx.save();
  for (const ripple of state.ripples) {
    const age = t - ripple.born;
    if (age >= RIPPLE_LIFE) continue;
    const progress = age / RIPPLE_LIFE;
    const fade = (1 - progress) ** 2;
    const radius = 9 + 58 * progress;
    ctx.strokeStyle = `hsla(${ripple.hue}, 95%, 68%, ${fade})`;
    ctx.shadowColor = `hsla(${ripple.hue}, 95%, 65%, ${fade})`;
    ctx.shadowBlur = 14;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(ripple.x, ripple.y, radius, 0, Math.PI * 2);
    ctx.stroke();
    ctx.shadowBlur = 0;
    ctx.fillStyle = `rgba(255, 255, 255, ${fade})`;
    ctx.beginPath();
    ctx.arc(ripple.x, ripple.y, Math.max(1, 4 * (1 - progress)), 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
}

function drawActiveRings() {
  ctx.save();
  for (const { point, pinching } of state.active) {
    ctx.strokeStyle = pinching
      ? "rgba(140, 255, 175, 0.9)"
      : "rgba(225, 230, 240, 0.55)";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.arc(point[0], point[1], 7, 0, Math.PI * 2);
    ctx.stroke();
  }
  ctx.restore();
}

function drawRuler() {
  const width = canvas.width;
  const height = canvas.height;
  const x0 = 90;
  const x1 = width - 90;
  const y = height - 80;
  const span = x1 - x0;

  ctx.save();
  ctx.lineCap = "butt";
  for (let x = x0; x < x1; x += 4) {
    const hue = hueFor((x - x0) / span);
    ctx.strokeStyle = `hsla(${hue}, 85%, 55%, 0.55)`;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(Math.min(x + 3, x1), y);
    ctx.stroke();
  }

  ctx.fillStyle = "rgba(160, 165, 175, 0.5)";
  for (let i = 0; i < NUM_STEPS; i++) {
    const x = x0 + (span * i) / (NUM_STEPS - 1);
    ctx.beginPath();
    ctx.arc(x, y, 1.2, 0, Math.PI * 2);
    ctx.fill();
  }

  ctx.font = '500 12px "Segoe UI", system-ui, sans-serif';
  ctx.fillStyle = "rgba(165, 172, 185, 0.72)";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ctx.fillText(noteName(ladderNote(0)), x0 - 14, y);
  ctx.textAlign = "left";
  ctx.fillText(noteName(ladderNote(NUM_STEPS - 1)), x1 + 14, y);

  if (state.lastPosition !== null) {
    const hue = hueFor(state.lastPosition);
    const x = x0 + span * state.lastPosition;
    ctx.fillStyle = `hsl(${hue}, 95%, 60%)`;
    ctx.shadowColor = `hsl(${hue}, 95%, 60%)`;
    ctx.shadowBlur = 18;
    ctx.beginPath();
    ctx.arc(x, y, 6, 0, Math.PI * 2);
    ctx.fill();
    ctx.shadowBlur = 0;
    ctx.fillStyle = "#ffffff";
    ctx.beginPath();
    ctx.arc(x, y, 2.6, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
}

function render(t) {
  const width = canvas.width;
  const height = canvas.height;

  ctx.clearRect(0, 0, width, height);
  if (video.readyState >= 2) {
    ctx.save();
    ctx.translate(width, 0);
    ctx.scale(-1, 1);
    ctx.drawImage(video, 0, 0, width, height);
    ctx.restore();
  }
  ctx.fillStyle = "rgba(6, 10, 20, 0.12)";
  ctx.fillRect(0, 0, width, height);

  drawHands();
  drawStrings(t);
  drawRipples(t);
  drawActiveRings();
  drawRuler();
}

// --- HUD --------------------------------------------------------------------
let toastTimer = 0;

function toast(message) {
  toastEl.textContent = message;
  toastEl.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toastEl.classList.remove("show"), 1500);
}

function updateHud(now) {
  const status = state.bothPinching
    ? "STRETCHING"
    : state.strings.length
      ? "strum with an open hand"
      : "pinch both hands to place a string";
  if (statusText.textContent !== status) statusText.textContent = status;
  statusEl.classList.toggle("playing", state.bothPinching);
  mutedEl.classList.toggle("hidden", !state.muted);

  const audioOff =
    !synth.enabled || !synth.ctx || synth.ctx.state !== "running";
  audioEl.classList.toggle("hidden", !audioOff);
  if (audioOff) {
    audioEl.textContent = synth.enabled ? "SOUND OFF — CLICK" : "NO AUDIO";
  }

  if (now - lastStatsAt > 250) {
    lastStatsAt = now;
    const text = `strings ${state.strings.length} · ${Math.round(fps)} fps`;
    if (statsEl.textContent !== text) statsEl.textContent = text;
  }
}

// --- Main loop --------------------------------------------------------------
function tick(now) {
  if (!running) return;

  if (video.readyState >= 2) {
    if (video.currentTime !== lastVideoTime) {
      lastVideoTime = video.currentTime;
      try {
        const result = landmarker.detectForVideo(video, now);
        updateHands(result, now / 1000);
      } catch (err) {
        console.error("Hand tracking error", err);
      }
    }
    render(now / 1000);
  }

  const delta = now - lastFrameTime;
  if (delta > 0 && delta < 1000) {
    fps = fps * 0.9 + (1000 / delta) * 0.1;
  }
  lastFrameTime = now;
  updateHud(now);

  requestAnimationFrame(tick);
}

// --- Sizing -----------------------------------------------------------------
function fitStage() {
  const aspect = (canvas.width || 16) / (canvas.height || 9);
  const viewportWidth = window.innerWidth;
  const viewportHeight = window.innerHeight;
  let width = viewportWidth;
  let height = width / aspect;
  if (height > viewportHeight) {
    height = viewportHeight;
    width = height * aspect;
  }
  stage.style.width = `${Math.floor(width)}px`;
  stage.style.height = `${Math.floor(height)}px`;
}

window.addEventListener("resize", fitStage);

// --- Landmarker -------------------------------------------------------------
async function createLandmarker() {
  const fileset = await FilesetResolver.forVisionTasks(WASM_PATH);
  const options = (delegate) => ({
    baseOptions: { modelAssetPath: MODEL_PATH, delegate },
    runningMode: "VIDEO",
    numHands: 2,
    minHandDetectionConfidence: 0.6,
    minHandPresenceConfidence: 0.6,
    minTrackingConfidence: 0.6,
  });
  try {
    return await HandLandmarker.createFromOptions(fileset, options("GPU"));
  } catch (err) {
    console.warn("GPU delegate unavailable, falling back to CPU", err);
    return await HandLandmarker.createFromOptions(fileset, options("CPU"));
  }
}

function cameraErrorMessage(err) {
  if (err && (err.name === "NotAllowedError" || err.name === "SecurityError")) {
    return "Camera permission was blocked. Allow it in the browser and try again.";
  }
  if (err && err.name === "NotFoundError") {
    return "No camera was found. Connect one and reload.";
  }
  return `Could not start: ${err && err.message ? err.message : err}`;
}


// --- Camera selection -------------------------------------------------------
// Chrome may default to a virtual camera (Iriun, OBS, ...) that returns black
// frames. Probe the stream and fall back to a camera that actually shows a
// picture, and expose a picker so the camera can be changed live.

const VIRTUAL_CAMERA =
  /(iriun|obs|virtual|droidcam|manycam|xsplit|snap camera|epocam|broadcast)/i;

let currentStream = null;

async function listCameras() {
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    return devices.filter((d) => d.kind === "videoinput" && d.deviceId);
  } catch (_) {
    return [];
  }
}

async function openStream(deviceId) {
  const constraints = {
    width: { ideal: 1280 },
    height: { ideal: 720 },
    ...(deviceId ? { deviceId: { exact: deviceId } } : { facingMode: "user" }),
  };
  return navigator.mediaDevices.getUserMedia({ video: constraints, audio: false });
}

async function attachStream(stream) {
  video.srcObject = stream;
  await new Promise((resolve) => {
    let settled = false;
    const finish = () => {
      if (!settled) {
        settled = true;
        resolve();
      }
    };
    if (video.readyState >= 1 && video.videoWidth) finish();
    video.onloadedmetadata = finish;
    setTimeout(finish, 1500);
  });
  try {
    await video.play();
  } catch (_) {
    /* autoplay restrictions are handled by the click gesture */
  }
  // Give auto-exposure a moment before judging the frame.
  await new Promise((resolve) => setTimeout(resolve, 450));
}

function frameIsBlack() {
  if (!video.videoWidth) return true;
  const probe = document.createElement("canvas");
  probe.width = 64;
  probe.height = 36;
  const g = probe.getContext("2d", { willReadFrequently: true });
  try {
    g.drawImage(video, 0, 0, probe.width, probe.height);
    const { data } = g.getImageData(0, 0, probe.width, probe.height);
    let sum = 0;
    for (let i = 0; i < data.length; i += 4) {
      sum += data[i] + data[i + 1] + data[i + 2];
    }
    return sum / (data.length / 4) / 3 < 1.5;
  } catch (_) {
    return false;
  }
}

async function startCamera(preferredId = null) {
  if (currentStream) {
    currentStream.getTracks().forEach((track) => track.stop());
    currentStream = null;
  }

  let stream = await openStream(preferredId);
  await attachStream(stream);
  if (!frameIsBlack()) {
    currentStream = stream;
    return stream;
  }

  // Black frames: try the remaining cameras, preferring non-virtual ones.
  const activeId = stream.getVideoTracks()[0]?.getSettings().deviceId;
  const devices = (await listCameras()).sort(
    (a, b) =>
      Number(VIRTUAL_CAMERA.test(a.label)) -
      Number(VIRTUAL_CAMERA.test(b.label)),
  );

  for (const device of devices) {
    if (!device.deviceId || device.deviceId === activeId) continue;
    let candidate = null;
    try {
      candidate = await openStream(device.deviceId);
    } catch (_) {
      continue;
    }
    await attachStream(candidate);
    if (!frameIsBlack()) {
      stream.getTracks().forEach((track) => track.stop());
      currentStream = candidate;
      return candidate;
    }
    candidate.getTracks().forEach((track) => track.stop());
  }

  // Nothing better found; keep the original stream.
  video.srcObject = stream;
  await attachStream(stream);
  currentStream = stream;
  return stream;
}

async function refreshCameraPicker() {
  const devices = await listCameras();
  if (devices.length < 2) {
    cameraPicker.classList.add("hidden");
    return;
  }
  const activeId = currentStream?.getVideoTracks()[0]?.getSettings().deviceId;
  cameraPicker.innerHTML = "";
  for (const device of devices) {
    const option = document.createElement("option");
    option.value = device.deviceId;
    option.textContent = device.label || "Camera";
    if (device.deviceId === activeId) option.selected = true;
    cameraPicker.appendChild(option);
  }
  cameraPicker.classList.remove("hidden");
}

// --- Start ------------------------------------------------------------------
startButton.addEventListener("click", async () => {
  startButton.disabled = true;
  errorEl.textContent = "";
  loadingEl.classList.remove("hidden");

  // Create/resume the AudioContext inside the click gesture, before the
  // camera permission wait can use up the browser's transient activation.
  const audioReady = synth.init().catch((err) => {
    console.warn("Audio unavailable", err);
  });

  try {
    loadingText.textContent = "Requesting camera…";
    await startCamera();

    canvas.width = video.videoWidth || 1280;
    canvas.height = video.videoHeight || 720;
    fitStage();

    loadingText.textContent = "Starting audio…";
    await audioReady;

    loadingText.textContent = "Loading hand tracking…";
    landmarker = await createLandmarker();

    loadingEl.classList.add("hidden");
    overlay.classList.add("closing");
    setTimeout(() => overlay.remove(), 500);

    running = true;
    lastFrameTime = performance.now();
    requestAnimationFrame(tick);
    await refreshCameraPicker();
    if (synth.ctx && synth.ctx.state !== "running") {
      toast("click anywhere to enable sound");
    } else {
      toast(
        frameIsBlack()
          ? "camera is dark — choose another camera"
          : "pinch both hands to begin",
      );
    }
  } catch (err) {
    console.error(err);
    loadingEl.classList.add("hidden");
    startButton.disabled = false;
    errorEl.textContent = cameraErrorMessage(err);
  }
});

// --- Keys -------------------------------------------------------------------
window.addEventListener("keydown", (event) => {
  if (!running) return;
  const key = event.key.toLowerCase();

  if (key === "c") {
    state.strings.length = 0;
    state.ripples.length = 0;
    toast("strings cleared");
  } else if (key === "u") {
    state.strings.pop();
    toast("removed last string");
  } else if (key === "m") {
    state.muted = !state.muted;
    synth.setMuted(state.muted);
    toast(state.muted ? "muted" : "sound on");
  } else if (key === "[" || key === "]") {
    const step = key === "[" ? -0.1 : 0.1;
    state.volume = Math.min(1, Math.max(0, Math.round((state.volume + step) * 10) / 10));
    synth.setVolume(state.volume);
    toast(`volume ${Math.round(state.volume * 100)}%`);
  }
});

cameraPicker.addEventListener("change", async () => {
  const deviceId = cameraPicker.value;
  if (!deviceId || !running) return;
  loadingText.textContent = "Switching camera…";
  loadingEl.classList.remove("hidden");
  try {
    await startCamera(deviceId);
    lastVideoTime = -1;
    if (video.videoWidth) {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      fitStage();
    }
    await refreshCameraPicker();
    toast("camera switched");
  } catch (err) {
    console.error(err);
    toast("could not switch camera");
  } finally {
    loadingEl.classList.add("hidden");
  }
});

document.addEventListener("visibilitychange", () => {
  if (document.hidden) {
    synth.release();
  } else {
    synth.resume();
  }
});

// Debug handle (also handy for checking the audio graph from DevTools).
window.airStrings = { state, synth };
