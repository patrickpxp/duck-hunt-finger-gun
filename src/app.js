import { FingerGunTracker, LM } from "./fingerGun.js";

// Official jsDelivr ESM + WASM URLs for @mediapipe/tasks-vision (always version-matched)
const MEDIAPIPE_BUNDLE_URL =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision/vision_bundle.mjs";
const MEDIAPIPE_WASM_URL =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision/wasm";
const HAND_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

// Hand bone connections for the PiP skeleton debug overlay
const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],       // Thumb
  [0, 5], [5, 6], [6, 7], [7, 8],       // Index
  [5, 9], [9, 10], [10, 11], [11, 12],  // Middle
  [9, 13], [13, 14], [14, 15], [15, 16],// Ring
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20], // Pinky
];

// DOM elements
const arenaCanvas = document.getElementById("arenaCanvas");
const arenaCtx = arenaCanvas.getContext("2d");

const videoEl = document.getElementById("webcam");
const pipCanvas = document.getElementById("pipCanvas");
const pipCtx = pipCanvas.getContext("2d");
const pipContainer = document.getElementById("pipContainer");

const startOverlay = document.getElementById("startOverlay");
const startBtn = document.getElementById("startBtn");
const statusText = document.getElementById("startStatus");

const hudPanel = document.getElementById("hudPanel");
const toggleHudBtn = document.getElementById("toggleHudBtn");
const pipSizeBtn = document.getElementById("pipSizeBtn");
const togglePipBtn = document.getElementById("togglePipBtn");

const statusBadge = document.getElementById("statusBadge");
const statFps = document.getElementById("statFps");
const statLatency = document.getElementById("statLatency");
const statDelegate = document.getElementById("statDelegate");
const statJerk = document.getElementById("statJerk");

const thumbMeterFill = document.getElementById("thumbMeterFill");
const thumbMeterValue = document.getElementById("thumbMeterValue");
const thumbFireMarker = document.getElementById("thumbFireMarker");
const thumbRearmMarker = document.getElementById("thumbRearmMarker");
const triggerStateLabel = document.getElementById("triggerStateLabel");

// Controls
const aimModeSelect = document.getElementById("aimMode");
const poseGateSelect = document.getElementById("poseGate");
const activeMarginInput = document.getElementById("activeMargin");
const activeMarginVal = document.getElementById("activeMarginVal");
const minCutoffInput = document.getElementById("minCutoff");
const minCutoffVal = document.getElementById("minCutoffVal");
const betaInput = document.getElementById("beta");
const betaVal = document.getElementById("betaVal");
const fireThresholdInput = document.getElementById("fireThreshold");
const fireThresholdVal = document.getElementById("fireThresholdVal");
const lookbackMsInput = document.getElementById("lookbackMs");
const lookbackMsVal = document.getElementById("lookbackMsVal");
const showGhostToggle = document.getElementById("showGhost");
const showTrailToggle = document.getElementById("showTrail");
const enableTriggerToggle = document.getElementById("enableTrigger");
const enableSoundToggle = document.getElementById("enableSound");
const clearShotsBtn = document.getElementById("clearShotsBtn");
const hudTooltip = document.getElementById("hudTooltip");

// Application state
const tracker = new FingerGunTracker();
let handLandmarker = null;
let activeDelegate = "GPU";
let running = false;
let lastVideoTime = -1;

let latestResult = null;
let latestLandmarks = null;
let inferMsAvg = 0;
let trackFrameCount = 0;
let fpsWindowStart = performance.now();
let currentTrackFps = 0;
let lastJerkPx = null;

const trail = [];
const shots = [];
let muzzleFlashUntil = 0;
let audioCtx = null;

// --- Crisp minimal synth pop for tactile trigger feedback ---
function playShotClick() {
  if (!enableSoundToggle.checked) return;
  try {
    if (!audioCtx) {
      audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    }
    if (audioCtx.state === "suspended") {
      audioCtx.resume();
    }
    const now = audioCtx.currentTime;
    const osc = audioCtx.createOscillator();
    const gain = audioCtx.createGain();
    osc.type = "triangle";
    osc.frequency.setValueAtTime(520, now);
    osc.frequency.exponentialRampToValueAtTime(95, now + 0.065);
    gain.gain.setValueAtTime(0.18, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.07);
    osc.connect(gain);
    gain.connect(audioCtx.destination);
    osc.start(now);
    osc.stop(now + 0.075);
  } catch {
    // Ignore audio errors if blocked
  }
}

// --- Canvas Sizing ---
function resizeArena() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = window.innerWidth;
  const h = window.innerHeight;
  arenaCanvas.width = Math.floor(w * dpr);
  arenaCanvas.height = Math.floor(h * dpr);
  arenaCanvas.style.width = `${w}px`;
  arenaCanvas.style.height = `${h}px`;
  arenaCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
}
window.addEventListener("resize", resizeArena);
resizeArena();

// --- Controls Binding ---
function syncControlsToTracker() {
  const activeMargin = parseFloat(activeMarginInput.value);
  const minCutoff = parseFloat(minCutoffInput.value);
  const beta = parseFloat(betaInput.value);
  const fireThreshold = parseFloat(fireThresholdInput.value);
  const rearmThreshold = Math.min(1.15, fireThreshold + 0.16);
  const lookbackMs = parseInt(lookbackMsInput.value, 10);

  activeMarginVal.textContent = `${Math.round(activeMargin * 100)}%`;
  minCutoffVal.textContent = minCutoff.toFixed(2);
  betaVal.textContent = beta.toFixed(1);
  fireThresholdVal.textContent = fireThreshold.toFixed(2);
  lookbackMsVal.textContent = `${lookbackMs} ms`;

  // Update visual markers on the thumb trigger gauge (scale 0..1.2)
  thumbFireMarker.style.left = `${Math.min(100, (fireThreshold / 1.2) * 100)}%`;
  thumbRearmMarker.style.left = `${Math.min(100, (rearmThreshold / 1.2) * 100)}%`;

  tracker.updateConfig({
    aimMode: aimModeSelect.value,
    poseGate: poseGateSelect.value,
    activeMargin,
    minCutoff,
    beta,
    fireThreshold,
    rearmThreshold,
    lookbackMs,
  });
}

[
  aimModeSelect,
  poseGateSelect,
  activeMarginInput,
  minCutoffInput,
  betaInput,
  fireThresholdInput,
  lookbackMsInput,
].forEach((el) => el.addEventListener("input", syncControlsToTracker));

syncControlsToTracker();

clearShotsBtn.addEventListener("click", () => {
  shots.length = 0;
  trail.length = 0;
  lastJerkPx = null;
  statJerk.textContent = "—";
});

toggleHudBtn.addEventListener("click", () => {
  const collapsed = hudPanel.classList.toggle("collapsed");
  toggleHudBtn.textContent = collapsed ? "Show Controls (H)" : "Hide Controls (H)";
});

togglePipBtn.addEventListener("click", () => {
  const hidden = pipContainer.classList.toggle("hidden");
  togglePipBtn.textContent = hidden ? "Show Camera (C)" : "Hide Camera (C)";
});

const pipSizes = [
  { label: "Large", cls: "" },
  { label: "Huge", cls: "pip-huge" },
  { label: "Compact", cls: "pip-compact" },
];
let pipSizeIdx = 0;

pipSizeBtn.addEventListener("click", () => {
  pipSizeIdx = (pipSizeIdx + 1) % pipSizes.length;
  pipContainer.classList.remove("pip-compact", "pip-huge");
  const { label, cls } = pipSizes[pipSizeIdx];
  if (cls) pipContainer.classList.add(cls);
  pipSizeBtn.textContent = `Camera: ${label} (V)`;
});

window.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
  if (e.key === "h" || e.key === "H") toggleHudBtn.click();
  if (e.key === "v" || e.key === "V") pipSizeBtn.click();
  if (e.key === "c" || e.key === "C") togglePipBtn.click();
  if (e.key === "r" || e.key === "R") clearShotsBtn.click();
});

// --- Instant Plain-English Tooltips for HUD Controls ---
function showControlTooltip(targetEl) {
  const text = targetEl.dataset.tip;
  if (!text) return;
  const title = targetEl.dataset.tipTitle || "";

  hudTooltip.textContent = "";
  if (title) {
    const heading = document.createElement("strong");
    heading.textContent = title;
    hudTooltip.appendChild(heading);
  }
  hudTooltip.appendChild(document.createTextNode(text));
  hudTooltip.classList.add("visible");
  hudTooltip.setAttribute("aria-hidden", "false");

  const panelRect = hudPanel.getBoundingClientRect();
  const rowRect = targetEl.getBoundingClientRect();
  const tipRect = hudTooltip.getBoundingClientRect();

  const left = Math.min(panelRect.right + 12, window.innerWidth - tipRect.width - 12);
  const top = Math.max(
    12,
    Math.min(rowRect.top - 4, window.innerHeight - tipRect.height - 12)
  );
  hudTooltip.style.left = `${left}px`;
  hudTooltip.style.top = `${top}px`;
}

function hideControlTooltip() {
  hudTooltip.classList.remove("visible");
  hudTooltip.setAttribute("aria-hidden", "true");
}

document.querySelectorAll(".has-tip").forEach((el) => {
  el.addEventListener("mouseenter", () => showControlTooltip(el));
  el.addEventListener("mouseleave", hideControlTooltip);
  el.addEventListener("focusin", () => showControlTooltip(el));
  el.addEventListener("focusout", hideControlTooltip);
});

hudPanel.addEventListener("scroll", hideControlTooltip);

// --- MediaPipe Initialization ---
async function initHandLandmarker() {
  statusText.textContent = "Loading MediaPipe Hand Landmarker (~9 MB)...";
  const visionModule = await import(MEDIAPIPE_BUNDLE_URL);
  const { FilesetResolver, HandLandmarker } = visionModule;

  const vision = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_URL);

  const baseOptions = {
    modelAssetPath: HAND_MODEL_URL,
  };

  const commonConfig = {
    runningMode: "VIDEO",
    numHands: 1,
    minHandDetectionConfidence: 0.5,
    minHandPresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  };

  try {
    handLandmarker = await HandLandmarker.createFromOptions(vision, {
      baseOptions: { ...baseOptions, delegate: "GPU" },
      ...commonConfig,
    });
    activeDelegate = "GPU";
  } catch (gpuErr) {
    console.warn("GPU delegate failed, falling back to CPU:", gpuErr);
    handLandmarker = await HandLandmarker.createFromOptions(vision, {
      baseOptions: { ...baseOptions, delegate: "CPU" },
      ...commonConfig,
    });
    activeDelegate = "CPU";
  }
  statDelegate.textContent = activeDelegate;
}

async function initWebcam() {
  statusText.textContent = "Requesting webcam (640×480 @ 60fps)...";
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: false,
    video: {
      facingMode: "user",
      width: { ideal: 640 },
      height: { ideal: 480 },
      frameRate: { ideal: 60, min: 30 },
    },
  });

  videoEl.srcObject = stream;
  await new Promise((resolve) => {
    videoEl.onloadedmetadata = () => resolve();
  });
  await videoEl.play();

  pipCanvas.width = videoEl.videoWidth || 640;
  pipCanvas.height = videoEl.videoHeight || 480;
}

startBtn.addEventListener("click", async () => {
  startBtn.disabled = true;
  startBtn.textContent = "Starting...";
  try {
    await Promise.all([initHandLandmarker(), initWebcam()]);
    startOverlay.classList.add("hidden");
    running = true;
    fpsWindowStart = performance.now();
    requestAnimationFrame(loop);
  } catch (err) {
    console.error(err);
    statusText.textContent = `Error: ${err.message || err}`;
    startBtn.disabled = false;
    startBtn.textContent = "Retry Webcam & Model";
  }
});

// --- Rendering Helpers ---
function drawCalibrationBackdrop(w, h) {
  arenaCtx.fillStyle = "#0b0e14";
  arenaCtx.fillRect(0, 0, w, h);

  // Subtle calibration grid
  arenaCtx.strokeStyle = "rgba(255, 255, 255, 0.04)";
  arenaCtx.lineWidth = 1;
  const step = 80;
  arenaCtx.beginPath();
  for (let x = step; x < w; x += step) {
    arenaCtx.moveTo(x, 0);
    arenaCtx.lineTo(x, h);
  }
  for (let y = step; y < h; y += step) {
    arenaCtx.moveTo(0, y);
    arenaCtx.lineTo(w, y);
  }
  arenaCtx.stroke();

  // Reference test bullseyes (center + 4 corners) so user can judge accuracy & corner reachability
  const targets = [
    { x: w * 0.5, y: h * 0.5, label: "CENTER" },
    { x: 96, y: 96, label: "TL" },
    { x: w - 96, y: 96, label: "TR" },
    { x: 96, y: h - 96, label: "BL" },
    { x: w - 96, y: h - 96, label: "BR" },
  ];

  for (const t of targets) {
    arenaCtx.strokeStyle = "rgba(255, 255, 255, 0.12)";
    arenaCtx.lineWidth = 1;
    arenaCtx.beginPath();
    arenaCtx.arc(t.x, t.y, 26, 0, Math.PI * 2);
    arenaCtx.stroke();

    arenaCtx.beginPath();
    arenaCtx.arc(t.x, t.y, 8, 0, Math.PI * 2);
    arenaCtx.stroke();

    arenaCtx.beginPath();
    arenaCtx.moveTo(t.x - 34, t.y);
    arenaCtx.lineTo(t.x + 34, t.y);
    arenaCtx.moveTo(t.x, t.y - 34);
    arenaCtx.lineTo(t.x, t.y + 34);
    arenaCtx.stroke();

    arenaCtx.fillStyle = "rgba(255, 255, 255, 0.24)";
    arenaCtx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
    arenaCtx.textAlign = "center";
    arenaCtx.fillText(t.label, t.x, t.y + 42);
  }
}

function drawArena(nowMs) {
  const w = window.innerWidth;
  const h = window.innerHeight;

  drawCalibrationBackdrop(w, h);

  // Draw motion trail (optional)
  if (showTrailToggle.checked && trail.length > 1) {
    for (let i = 1; i < trail.length; i++) {
      const a = trail[i - 1];
      const b = trail[i];
      const age = (nowMs - b.t) / 450;
      if (age >= 1) continue;
      arenaCtx.strokeStyle = `rgba(255, 59, 68, ${(1 - age) * 0.45})`;
      arenaCtx.lineWidth = Math.max(1.5, (1 - age) * 5);
      arenaCtx.lineCap = "round";
      arenaCtx.beginPath();
      arenaCtx.moveTo(a.x * w, a.y * h);
      arenaCtx.lineTo(b.x * w, b.y * h);
      arenaCtx.stroke();
    }
  }

  // Draw recent shots (anti-flinch compensated point + live jerk delta line)
  for (let i = shots.length - 1; i >= 0; i--) {
    const s = shots[i];
    const age = nowMs - s.timestampMs;
    if (age > 4500) {
      shots.splice(i, 1);
      continue;
    }
    const alpha = Math.max(0, 1 - age / 4500);
    const sx = s.x * w;
    const sy = s.y * h;
    const lx = s.liveX * w;
    const ly = s.liveY * h;

    // Show jerk compensation vector if anti-flinch moved the shot
    if (Math.hypot(lx - sx, ly - sy) > 3) {
      arenaCtx.strokeStyle = `rgba(56, 189, 248, ${alpha * 0.65})`;
      arenaCtx.lineWidth = 1.5;
      arenaCtx.setLineDash([3, 3]);
      arenaCtx.beginPath();
      arenaCtx.moveTo(lx, ly);
      arenaCtx.lineTo(sx, sy);
      arenaCtx.stroke();
      arenaCtx.setLineDash([]);

      arenaCtx.fillStyle = `rgba(56, 189, 248, ${alpha * 0.5})`;
      arenaCtx.beginPath();
      arenaCtx.arc(lx, ly, 3.5, 0, Math.PI * 2);
      arenaCtx.fill();
    }

    // Impact ring
    const ringRadius = age < 180 ? 10 + (age / 180) * 26 : 10;
    arenaCtx.strokeStyle = `rgba(255, 224, 102, ${alpha * 0.9})`;
    arenaCtx.lineWidth = 2;
    arenaCtx.beginPath();
    arenaCtx.arc(sx, sy, ringRadius, 0, Math.PI * 2);
    arenaCtx.stroke();

    // Shot center marker
    arenaCtx.fillStyle = `rgba(255, 238, 153, ${alpha})`;
    arenaCtx.beginPath();
    arenaCtx.arc(sx, sy, 4, 0, Math.PI * 2);
    arenaCtx.fill();
  }

  // Draw raw (unfiltered) ghost dot only while finger gun is actively detected
  const isFingerGunActive = Boolean(latestResult?.handDetected && latestResult?.poseValid);

  if (showGhostToggle.checked && isFingerGunActive && latestResult?.rawAim) {
    const gx = latestResult.rawAim.x * w;
    const gy = latestResult.rawAim.y * h;
    arenaCtx.strokeStyle = "rgba(56, 189, 248, 0.7)";
    arenaCtx.lineWidth = 1.5;
    arenaCtx.beginPath();
    arenaCtx.arc(gx, gy, 7, 0, Math.PI * 2);
    arenaCtx.stroke();
  }

  // Draw the primary RED DOT laser pointer only when a finger gun is detected
  if (isFingerGunActive && latestResult?.aim) {
    const x = latestResult.aim.x * w;
    const y = latestResult.aim.y * h;
    const flashing = nowMs < muzzleFlashUntil;

    // Outer glow
    const glowRadius = flashing ? 42 : 28;
    const grad = arenaCtx.createRadialGradient(x, y, 2, x, y, glowRadius);
    if (flashing) {
      grad.addColorStop(0, "rgba(255, 255, 220, 0.95)");
      grad.addColorStop(0.35, "rgba(255, 110, 64, 0.65)");
      grad.addColorStop(1, "rgba(255, 59, 68, 0)");
    } else {
      grad.addColorStop(0, "rgba(255, 59, 68, 0.85)");
      grad.addColorStop(0.45, "rgba(255, 36, 48, 0.30)");
      grad.addColorStop(1, "rgba(255, 36, 48, 0)");
    }

    arenaCtx.fillStyle = grad;
    arenaCtx.beginPath();
    arenaCtx.arc(x, y, glowRadius, 0, Math.PI * 2);
    arenaCtx.fill();

    // Solid laser core
    arenaCtx.fillStyle = flashing ? "#fff7d6" : "#ff2430";
    arenaCtx.beginPath();
    arenaCtx.arc(x, y, flashing ? 10 : 8, 0, Math.PI * 2);
    arenaCtx.fill();

    // Bright pinpoint center
    arenaCtx.fillStyle = "#ffe3e5";
    arenaCtx.beginPath();
    arenaCtx.arc(x, y, 2.5, 0, Math.PI * 2);
    arenaCtx.fill();

    // Armed ring indicator when thumb is cocked & ready to fire
    if (enableTriggerToggle.checked && latestResult.triggerState === "ARMED") {
      arenaCtx.strokeStyle = "rgba(255, 59, 68, 0.65)";
      arenaCtx.lineWidth = 1.5;
      arenaCtx.beginPath();
      arenaCtx.arc(x, y, 16, 0, Math.PI * 2);
      arenaCtx.stroke();
    }
  }
}

function drawPipOverlay() {
  if (pipContainer.classList.contains("hidden")) return;

  const w = pipCanvas.width;
  const h = pipCanvas.height;
  pipCtx.clearRect(0, 0, w, h);

  // Draw mirrored webcam feed
  pipCtx.save();
  pipCtx.translate(w, 0);
  pipCtx.scale(-1, 1);
  pipCtx.drawImage(videoEl, 0, 0, w, h);
  pipCtx.restore();

  // Draw active-zone box (the area mapped to 0..100% of screen)
  const m = tracker.config.activeMargin;
  pipCtx.strokeStyle = "rgba(56, 189, 248, 0.65)";
  pipCtx.lineWidth = 2;
  pipCtx.setLineDash([6, 4]);
  pipCtx.strokeRect(m * w, m * h, (1 - 2 * m) * w, (1 - 2 * m) * h);
  pipCtx.setLineDash([]);

  // Draw 21 hand landmarks + skeleton (mirrored X to match video)
  if (latestLandmarks && latestLandmarks.length === 21) {
    for (const [aIdx, bIdx] of HAND_CONNECTIONS) {
      const a = latestLandmarks[aIdx];
      const b = latestLandmarks[bIdx];
      const isIndex = aIdx >= 5 && aIdx <= 8 && bIdx >= 5 && bIdx <= 8;
      const isThumb = aIdx >= 1 && aIdx <= 4 && bIdx >= 1 && bIdx <= 4;

      pipCtx.strokeStyle = isIndex
        ? "#ff3b44"
        : isThumb
        ? "#38bdf8"
        : "rgba(255, 255, 255, 0.55)";
      pipCtx.lineWidth = isIndex || isThumb ? 3 : 2;
      pipCtx.beginPath();
      pipCtx.moveTo((1 - a.x) * w, a.y * h);
      pipCtx.lineTo((1 - b.x) * w, b.y * h);
      pipCtx.stroke();
    }

    for (let i = 0; i < latestLandmarks.length; i++) {
      const pt = latestLandmarks[i];
      const isTip = i === LM.INDEX_TIP || i === LM.THUMB_TIP;
      pipCtx.fillStyle =
        i === LM.INDEX_TIP
          ? "#ff2430"
          : i === LM.THUMB_TIP
          ? "#38bdf8"
          : "#ffffff";
      pipCtx.beginPath();
      pipCtx.arc((1 - pt.x) * w, pt.y * h, isTip ? 5.5 : 3, 0, Math.PI * 2);
      pipCtx.fill();
    }
  }
}

function updateHudTelemetry(res) {
  if (!res || !res.handDetected) {
    statusBadge.textContent = "NO HAND DETECTED";
    statusBadge.className = "badge badge-idle";
    thumbMeterFill.style.width = "0%";
    thumbMeterValue.textContent = "—";
    triggerStateLabel.textContent = "DISARMED";
    return;
  }

  if (res.poseValid) {
    statusBadge.textContent = "FINGER GUN LOCKED";
    statusBadge.className = "badge badge-locked";
  } else {
    statusBadge.textContent = "HAND SEEN — POINT INDEX";
    statusBadge.className = "badge badge-warn";
  }

  const metric = res.pose.thumbHammerMetric;
  const pct = Math.min(100, Math.max(0, (metric / 1.2) * 100));
  thumbMeterFill.style.width = `${pct}%`;
  thumbMeterFill.style.background =
    metric <= tracker.config.fireThreshold
      ? "#ff3b44"
      : metric >= tracker.config.rearmThreshold
      ? "#22c55e"
      : "#f59e0b";
  thumbMeterValue.textContent = metric.toFixed(2);
  triggerStateLabel.textContent = enableTriggerToggle.checked ? res.triggerState : "OFF";
}

// --- Main Animation Loop ---
function loop(nowMs) {
  if (!running) return;

  // Only invoke MediaPipe when the webcam delivers a fresh frame
  if (videoEl.readyState >= 2 && videoEl.currentTime !== lastVideoTime) {
    lastVideoTime = videoEl.currentTime;

    const t0 = performance.now();
    const mpResult = handLandmarker.detectForVideo(videoEl, t0);
    const dtInfer = performance.now() - t0;

    inferMsAvg = inferMsAvg === 0 ? dtInfer : inferMsAvg * 0.88 + dtInfer * 0.12;
    statLatency.textContent = `${inferMsAvg.toFixed(1)} ms`;

    trackFrameCount++;
    if (nowMs - fpsWindowStart >= 500) {
      currentTrackFps = (trackFrameCount * 1000) / (nowMs - fpsWindowStart);
      statFps.textContent = `${Math.round(currentTrackFps)} fps`;
      trackFrameCount = 0;
      fpsWindowStart = nowMs;
    }

    const landmarks = mpResult.landmarks?.[0] || null;
    const worldLandmarks = mpResult.worldLandmarks?.[0] || null;
    latestLandmarks = landmarks;

    const res = tracker.update(landmarks, worldLandmarks, nowMs);
    latestResult = res;

    if (res.handDetected && res.poseValid && res.aim) {
      trail.push({ x: res.aim.x, y: res.aim.y, t: nowMs });
      while (trail.length > 28) trail.shift();
    } else {
      trail.length = 0;
    }

    if (enableTriggerToggle.checked && res.fired && res.shot) {
      shots.push(res.shot);
      muzzleFlashUntil = nowMs + 95;
      playShotClick();

      const dxPx = (res.shot.liveX - res.shot.x) * window.innerWidth;
      const dyPx = (res.shot.liveY - res.shot.y) * window.innerHeight;
      lastJerkPx = Math.hypot(dxPx, dyPx);
      statJerk.textContent = `${Math.round(lastJerkPx)} px`;
    }

    updateHudTelemetry(res);
    drawPipOverlay();
  }

  drawArena(nowMs);
  requestAnimationFrame(loop);
}
