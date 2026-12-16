import { OneEuroFilter2D, AimHistoryBuffer } from "./filters.js";

// MediaPipe 21 Hand Landmark indices
export const LM = Object.freeze({
  WRIST: 0,
  THUMB_CMC: 1,
  THUMB_MCP: 2,
  THUMB_IP: 3,
  THUMB_TIP: 4,
  INDEX_MCP: 5,
  INDEX_PIP: 6,
  INDEX_DIP: 7,
  INDEX_TIP: 8,
  MIDDLE_MCP: 9,
  MIDDLE_PIP: 10,
  MIDDLE_DIP: 11,
  MIDDLE_TIP: 12,
  RING_MCP: 13,
  RING_PIP: 14,
  RING_DIP: 15,
  RING_TIP: 16,
  PINKY_MCP: 17,
  PINKY_PIP: 18,
  PINKY_DIP: 19,
  PINKY_TIP: 20,
});

function dist2D(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function dist3D(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y, (a.z || 0) - (b.z || 0));
}

function clamp(v, min, max) {
  return Math.min(max, Math.max(min, v));
}

/**
 * Computes scale-invariant finger-gun pose metrics from 21 hand landmarks.
 * Uses palm scale = dist(WRIST, MIDDLE_MCP) so thresholds work whether the
 * player sits 40cm or 120cm from the webcam.
 */
export function analyzeHandPose(landmarks, worldLandmarks = null) {
  const pts = worldLandmarks && worldLandmarks.length === 21 ? worldLandmarks : landmarks;
  const distFn = worldLandmarks ? dist3D : dist2D;

  const wrist = pts[LM.WRIST];
  const palmScale = Math.max(distFn(wrist, pts[LM.MIDDLE_MCP]), 1e-4);

  // Orientation-robust extension checks using distance-to-wrist ratios
  // (works pointing up, sideways, or straight at the camera, unlike naive tip.y < pip.y)
  const indexTipW = distFn(pts[LM.INDEX_TIP], wrist);
  const indexPipW = distFn(pts[LM.INDEX_PIP], wrist);
  const indexMcpW = distFn(pts[LM.INDEX_MCP], wrist);

  // When pointing straight into the webcam lens (foreshortening), 2D indexTipW shrinks,
  // so checking worldLandmarks (3D) or checking tip > mcp keeps it robust.
  const indexExtended = indexTipW > indexPipW * 1.04 && indexTipW > indexMcpW * 1.2;

  const isCurled = (tipIdx, pipIdx, mcpIdx) => {
    const tipW = distFn(pts[tipIdx], wrist);
    const pipW = distFn(pts[pipIdx], wrist);
    const tipToMcp = distFn(pts[tipIdx], pts[mcpIdx]) / palmScale;
    return tipW < pipW * 1.06 || tipToMcp < 0.62;
  };

  const middleCurled = isCurled(LM.MIDDLE_TIP, LM.MIDDLE_PIP, LM.MIDDLE_MCP);
  const ringCurled = isCurled(LM.RING_TIP, LM.RING_PIP, LM.RING_MCP);
  const pinkyCurled = isCurled(LM.PINKY_TIP, LM.PINKY_PIP, LM.PINKY_MCP);
  const curledCount = Number(middleCurled) + Number(ringCurled) + Number(pinkyCurled);

  // Finger-gun pose: index extended + at least 2 of (middle, ring, pinky) curled
  // (tolerates "double barrel" index+middle extended or relaxed pinky)
  const isStrictFingerGun = indexExtended && curledCount >= 2;
  const isRelaxedPointer = indexExtended && curledCount >= 1;

  // Thumb hammer trigger metric:
  // Normalized min distance from thumb tip (4) to index knuckle/shaft (5, 6)
  // Cocked (thumb up): ~0.80 - 1.15; Dropped (fired): ~0.25 - 0.48
  const dThumbIndexMcp = distFn(pts[LM.THUMB_TIP], pts[LM.INDEX_MCP]) / palmScale;
  const dThumbIndexPip = distFn(pts[LM.THUMB_TIP], pts[LM.INDEX_PIP]) / palmScale;
  const thumbHammerMetric = Math.min(dThumbIndexMcp, dThumbIndexPip);

  return {
    palmScale,
    indexExtended,
    middleCurled,
    ringCurled,
    pinkyCurled,
    curledCount,
    isStrictFingerGun,
    isRelaxedPointer,
    thumbHammerMetric,
  };
}

/**
 * Computes raw mirrored normalized screen aim point [0..1, 0..1]
 * using the chosen aim mode and active-zone box remapping.
 */
export function computeAimPoint(landmarks, { aimMode = "hybrid", activeMargin = 0.18, barrelLead = 0.35 } = {}) {
  const tip = landmarks[LM.INDEX_TIP];
  const pip = landmarks[LM.INDEX_PIP];
  const mcp = landmarks[LM.INDEX_MCP];

  let camX;
  let camY;

  if (aimMode === "tip") {
    // Classic 1:1 fingertip mapping
    camX = tip.x;
    camY = tip.y;
  } else if (aimMode === "barrel") {
    // Tip + clamped 2D directional lead along MCP -> TIP so wrist pitch/yaw steers the dot
    const dx = tip.x - mcp.x;
    const dy = tip.y - mcp.y;
    const len = Math.hypot(dx, dy);
    // Clamp lead magnitude so foreshortening or rapid curl never explodes the cursor
    const maxLead = 0.12;
    const scale = len > 1e-4 ? Math.min(barrelLead, maxLead / len) : 0;
    camX = tip.x + dx * scale;
    camY = tip.y + dy * scale;
  } else {
    // "hybrid" (recommended): blends index tip (65%) with PIP knuckle (35%)
    // Feels immediate like a laser pointer while absorbing thumb-trigger tendon flinch
    camX = tip.x * 0.65 + pip.x * 0.35;
    camY = tip.y * 0.65 + pip.y * 0.35;
  }

  // Mirror X so moving your hand right moves the red dot right
  const mirroredX = 1 - camX;
  const mirroredY = camY;

  // Remap inner active box [margin .. 1 - margin] to full [0 .. 1] screen
  const margin = clamp(activeMargin, 0, 0.38);
  const span = Math.max(1 - 2 * margin, 0.1);
  const screenX = clamp((mirroredX - margin) / span, 0, 1);
  const screenY = clamp((mirroredY - margin) / span, 0, 1);

  return { x: screenX, y: screenY, mirroredX, mirroredY };
}

/**
 * Stateful Finger-Gun Tracker:
 * - Filters aim coordinates with a One-Euro Filter
 * - Maintains a rolling lookback buffer for anti-flinch shot latching
 * - Runs a hysteresis Schmitt-trigger state machine for thumb-drop firing
 */
export class FingerGunTracker {
  constructor(config = {}) {
    this.config = {
      aimMode: "hybrid",        // "hybrid" | "tip" | "barrel"
      poseGate: "relaxed",      // "always" | "relaxed" | "strict"
      activeMargin: 0.18,       // webcam active-box border crop (0..0.35)
      barrelLead: 0.35,         // lead multiplier in "barrel" mode
      minCutoff: 1.2,           // One-Euro Filter base cutoff (Hz)
      beta: 15.0,               // One-Euro Filter speed responsiveness (normalized [0..1] coords)
      fireThreshold: 0.50,      // normalized thumb metric <= fires
      rearmThreshold: 0.66,     // normalized thumb metric >= re-arms
      cooldownMs: 200,          // minimum ms between shots
      lookbackMs: 90,           // anti-flinch aim lookback window (ms)
      freezeAfterShotMs: 75,    // brief reticle stabilization on shot
      ...config,
    };

    this.filter = new OneEuroFilter2D({
      minCutoff: this.config.minCutoff,
      beta: this.config.beta,
    });
    this.history = new AimHistoryBuffer(400);

    // Trigger state machine: "DISARMED" | "ARMED" | "COOLDOWN"
    this.triggerState = "DISARMED";
    this.lastShotMs = -Infinity;
    this.freezeUntilMs = -Infinity;
    this.frozenAim = null;
    this.lastAim = null;
  }

  updateConfig(partial) {
    Object.assign(this.config, partial);
    this.filter.updateParams({
      minCutoff: this.config.minCutoff,
      beta: this.config.beta,
    });
  }

  reset() {
    this.filter.reset();
    this.history.clear();
    this.triggerState = "DISARMED";
    this.frozenAim = null;
    this.lastAim = null;
  }

  /**
   * Process one frame of hand landmarks.
   * @param {Array<{x:number,y:number,z:number}> | null} landmarks
   * @param {Array<{x:number,y:number,z:number}> | null} worldLandmarks
   * @param {number} timestampMs
   */
  update(landmarks, worldLandmarks, timestampMs) {
    if (!landmarks || landmarks.length < 21) {
      this.triggerState = "DISARMED";
      return {
        handDetected: false,
        poseValid: false,
        aim: this.lastAim,
        rawAim: null,
        fired: false,
        shot: null,
        triggerState: this.triggerState,
        pose: null,
      };
    }

    const pose = analyzeHandPose(landmarks, worldLandmarks);

    let poseValid = true;
    if (this.config.poseGate === "strict") {
      poseValid = pose.isStrictFingerGun;
    } else if (this.config.poseGate === "relaxed") {
      poseValid = pose.isRelaxedPointer;
    }

    const rawAim = computeAimPoint(landmarks, {
      aimMode: this.config.aimMode,
      activeMargin: this.config.activeMargin,
      barrelLead: this.config.barrelLead,
    });

    // Apply One-Euro Filter
    const filtered = this.filter.filter(rawAim.x, rawAim.y, timestampMs);
    this.history.push(filtered.x, filtered.y, timestampMs);

    // Optional short post-shot freeze so the red dot feels steady through recoil
    let displayAim = filtered;
    if (timestampMs < this.freezeUntilMs && this.frozenAim) {
      displayAim = this.frozenAim;
    }
    this.lastAim = displayAim;

    // Hysteresis trigger state machine (thumb hammer drop)
    let fired = false;
    let shot = null;
    const m = pose.thumbHammerMetric;

    if (!poseValid) {
      this.triggerState = "DISARMED";
    } else {
      if (this.triggerState === "COOLDOWN") {
        if (timestampMs - this.lastShotMs >= this.config.cooldownMs && m >= this.config.rearmThreshold) {
          this.triggerState = "ARMED";
        }
      } else if (this.triggerState === "DISARMED") {
        if (m >= this.config.rearmThreshold) {
          this.triggerState = "ARMED";
        }
      } else if (this.triggerState === "ARMED") {
        if (m <= this.config.fireThreshold && timestampMs - this.lastShotMs >= this.config.cooldownMs) {
          fired = true;
          this.lastShotMs = timestampMs;
          this.triggerState = "COOLDOWN";

          const lookbackAim =
            this.history.sampleAtLookback(timestampMs, this.config.lookbackMs) || filtered;

          this.frozenAim = { x: lookbackAim.x, y: lookbackAim.y };
          this.freezeUntilMs = timestampMs + this.config.freezeAfterShotMs;
          displayAim = this.frozenAim;
          this.lastAim = displayAim;

          shot = {
            x: lookbackAim.x,
            y: lookbackAim.y,
            liveX: filtered.x,
            liveY: filtered.y,
            jerkNorm: Math.hypot(filtered.x - lookbackAim.x, filtered.y - lookbackAim.y),
            timestampMs,
          };
        }
      }
    }

    return {
      handDetected: true,
      poseValid,
      aim: displayAim,
      rawAim: { x: rawAim.x, y: rawAim.y },
      fired,
      shot,
      triggerState: this.triggerState,
      pose,
    };
  }
}
