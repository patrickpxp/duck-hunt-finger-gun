import test from "node:test";
import assert from "node:assert/strict";
import { OneEuroFilter, AimHistoryBuffer } from "../src/filters.js";
import { analyzeHandPose, computeAimPoint, FingerGunTracker, LM } from "../src/fingerGun.js";

function makeFingerGunLandmarks({ scale = 1, offsetX = 0.5, offsetY = 0.5, thumbUp = true } = {}) {
  const pts = Array.from({ length: 21 }, () => ({ x: offsetX, y: offsetY, z: 0 }));
  const p = (dx, dy, dz = 0) => ({
    x: offsetX + dx * scale,
    y: offsetY + dy * scale,
    z: dz * scale,
  });

  pts[LM.WRIST] = p(0, 0);
  pts[LM.MIDDLE_MCP] = p(0.02, -0.10); // palmScale = ~0.102 * scale

  // Index extended horizontally/up-left (finger gun barrel)
  pts[LM.INDEX_MCP] = p(-0.04, -0.09);
  pts[LM.INDEX_PIP] = p(-0.11, -0.10);
  pts[LM.INDEX_DIP] = p(-0.16, -0.105);
  pts[LM.INDEX_TIP] = p(-0.21, -0.11);

  // Thumb: cocked UP vs dropped onto index knuckle
  pts[LM.THUMB_CMC] = p(-0.02, -0.04);
  pts[LM.THUMB_MCP] = p(-0.04, -0.08);
  pts[LM.THUMB_IP] = thumbUp ? p(-0.05, -0.14) : p(-0.06, -0.095);
  pts[LM.THUMB_TIP] = thumbUp ? p(-0.05, -0.19) : p(-0.075, -0.10);

  // Middle, ring, pinky curled close to palm
  pts[LM.MIDDLE_PIP] = p(0.02, -0.11);
  pts[LM.MIDDLE_DIP] = p(0.02, -0.08);
  pts[LM.MIDDLE_TIP] = p(0.02, -0.06);

  pts[LM.RING_MCP] = p(0.05, -0.09);
  pts[LM.RING_PIP] = p(0.05, -0.10);
  pts[LM.RING_DIP] = p(0.05, -0.07);
  pts[LM.RING_TIP] = p(0.05, -0.05);

  pts[LM.PINKY_MCP] = p(0.08, -0.08);
  pts[LM.PINKY_PIP] = p(0.08, -0.09);
  pts[LM.PINKY_DIP] = p(0.08, -0.06);
  pts[LM.PINKY_TIP] = p(0.08, -0.04);

  return pts;
}

test("OneEuroFilter damps small high-frequency jitter while tracking fast jumps", () => {
  const f = new OneEuroFilter({ minCutoff: 1.2, beta: 15.0 });
  let out = 0;
  // Oscillate +-0.005 around 0.5 at 60fps (typical webcam landmark micro-jitter)
  for (let i = 0; i < 30; i++) {
    const noisy = 0.5 + (i % 2 === 0 ? 0.005 : -0.005);
    out = f.filter(noisy, i * 16.67);
  }
  assert.ok(Math.abs(out - 0.5) < 0.003, `Expected damped jitter, got ${out}`);

  // Fast flick from 0.5 to 0.9 over ~100ms (6 frames)
  for (let i = 30; i < 36; i++) {
    out = f.filter(0.9, i * 16.67);
  }
  assert.ok(out > 0.86, `Expected fast flick response > 0.86, got ${out}`);
});

test("AimHistoryBuffer interpolates accurately at lookback timestamp", () => {
  const buf = new AimHistoryBuffer(400);
  buf.push(0.2, 0.2, 100);
  buf.push(0.4, 0.6, 200);
  buf.push(0.8, 0.8, 300);

  const sample = buf.sampleAtLookback(300, 150); // t = 150 -> midpoint of (0.2,0.2) and (0.4,0.6)
  assert.ok(Math.abs(sample.x - 0.3) < 1e-6);
  assert.ok(Math.abs(sample.y - 0.4) < 1e-6);
});

test("analyzeHandPose is scale-invariant across hand distances", () => {
  const near = analyzeHandPose(makeFingerGunLandmarks({ scale: 1.8, thumbUp: true }));
  const far = analyzeHandPose(makeFingerGunLandmarks({ scale: 0.6, thumbUp: true }));

  assert.equal(near.isStrictFingerGun, true);
  assert.equal(far.isStrictFingerGun, true);
  assert.ok(
    Math.abs(near.thumbHammerMetric - far.thumbHammerMetric) < 1e-6,
    `Expected scale invariance: near=${near.thumbHammerMetric}, far=${far.thumbHammerMetric}`
  );

  const fired = analyzeHandPose(makeFingerGunLandmarks({ scale: 1.0, thumbUp: false }));
  assert.ok(fired.thumbHammerMetric < 0.45, `Expected low metric when thumb dropped, got ${fired.thumbHammerMetric}`);
  assert.ok(near.thumbHammerMetric > 0.85, `Expected high metric when thumb cocked, got ${near.thumbHammerMetric}`);
});

test("computeAimPoint mirrors X and remaps active box cleanly", () => {
  const pts = makeFingerGunLandmarks({ scale: 1.0, offsetX: 0.5, offsetY: 0.5 });
  // Put index tip at x = 0.20 (mirrored = 0.80), y = 0.50
  pts[LM.INDEX_TIP] = { x: 0.20, y: 0.50, z: 0 };
  const aim = computeAimPoint(pts, { aimMode: "tip", activeMargin: 0.20 });
  // mirroredX = 0.80, active box [0.20..0.80] => screenX = 1.0
  assert.ok(Math.abs(aim.x - 1.0) < 1e-6);
  assert.ok(Math.abs(aim.y - 0.5) < 1e-6);
});

test("FingerGunTracker fires once with hysteresis and compensates trigger flinch", () => {
  const tracker = new FingerGunTracker({
    aimMode: "tip",
    activeMargin: 0,
    minCutoff: 10, // minimal smoothing so test assertions are clear
    beta: 0,
    fireThreshold: 0.50,
    rearmThreshold: 0.70,
    cooldownMs: 200,
    lookbackMs: 100,
  });

  // Steady aim with thumb cocked for 200ms
  let res;
  for (let t = 0; t <= 200; t += 20) {
    const pts = makeFingerGunLandmarks({ offsetX: 0.5, offsetY: 0.5, thumbUp: true });
    res = tracker.update(pts, null, t);
    assert.equal(res.fired, false);
  }
  assert.equal(res.triggerState, "ARMED");
  const steadyAim = { ...res.aim };

  // At t=220ms, player drops thumb AND flinches hand downward/right by 0.08
  const flinchPts = makeFingerGunLandmarks({ offsetX: 0.58, offsetY: 0.58, thumbUp: false });
  const shotRes = tracker.update(flinchPts, null, 220);

  assert.equal(shotRes.fired, true);
  assert.equal(shotRes.triggerState, "COOLDOWN");
  // Shot coordinate should match pre-flinch steadyAim (~100ms earlier), not flinched position
  assert.ok(
    Math.hypot(shotRes.shot.x - steadyAim.x, shotRes.shot.y - steadyAim.y) < 0.015,
    "Anti-flinch lookback should preserve pre-recoil aim"
  );
  assert.ok(shotRes.shot.jerkNorm > 0.04, "Should record non-zero measured trigger jerk");

  // Holding thumb down must NOT double-fire
  const holdRes = tracker.update(flinchPts, null, 450);
  assert.equal(holdRes.fired, false);
  assert.equal(holdRes.triggerState, "COOLDOWN");

  // Re-cocking thumb after cooldown re-arms
  const rearmPts = makeFingerGunLandmarks({ offsetX: 0.5, offsetY: 0.5, thumbUp: true });
  const rearmRes = tracker.update(rearmPts, null, 470);
  assert.equal(rearmRes.fired, false);
  assert.equal(rearmRes.triggerState, "ARMED");
});
