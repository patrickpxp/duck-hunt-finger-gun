/**
 * One-Euro Filter (Casiez, Roussel, Vogel — CHI 2012)
 * Adaptive low-pass filter: heavy smoothing at low speeds (kills jitter),
 * minimal lag at high speeds (snappy flicks).
 */
export class LowPassFilter {
  constructor(alpha = 1.0) {
    this.alpha = alpha;
    this.initialized = false;
    this.s = 0;
  }

  filter(value, alpha = this.alpha) {
    if (!this.initialized) {
      this.initialized = true;
      this.s = value;
      return value;
    }
    this.s = alpha * value + (1 - alpha) * this.s;
    return this.s;
  }

  reset() {
    this.initialized = false;
    this.s = 0;
  }
}

export class OneEuroFilter {
  /**
   * @param {object} opts
   * @param {number} opts.minCutoff Minimum cutoff frequency (Hz). Lower = steadier when still.
   * @param {number} opts.beta Speed coefficient. Higher = less lag on fast movements.
   * @param {number} opts.dCutoff Derivative cutoff frequency (Hz).
   */
  constructor({ minCutoff = 1.2, beta = 15.0, dCutoff = 1.0 } = {}) {
    this.minCutoff = minCutoff;
    this.beta = beta;
    this.dCutoff = dCutoff;
    this.xFilter = new LowPassFilter();
    this.dxFilter = new LowPassFilter();
    this.lastTimeSec = null;
    this.lastRaw = null;
  }

  static alpha(cutoff, dt) {
    const tau = 1.0 / (2 * Math.PI * Math.max(cutoff, 1e-5));
    return 1.0 / (1.0 + tau / Math.max(dt, 1e-5));
  }

  updateParams({ minCutoff, beta, dCutoff } = {}) {
    if (typeof minCutoff === "number") this.minCutoff = minCutoff;
    if (typeof beta === "number") this.beta = beta;
    if (typeof dCutoff === "number") this.dCutoff = dCutoff;
  }

  filter(value, timestampMs) {
    const tSec = timestampMs / 1000;
    if (this.lastTimeSec === null) {
      this.lastTimeSec = tSec;
      this.lastRaw = value;
      this.dxFilter.filter(0, 1);
      return this.xFilter.filter(value, 1);
    }

    const dt = Math.max(tSec - this.lastTimeSec, 1 / 240);
    this.lastTimeSec = tSec;

    const dValue = (value - this.lastRaw) / dt;
    this.lastRaw = value;

    const edValue = this.dxFilter.filter(dValue, OneEuroFilter.alpha(this.dCutoff, dt));
    const cutoff = this.minCutoff + this.beta * Math.abs(edValue);
    return this.xFilter.filter(value, OneEuroFilter.alpha(cutoff, dt));
  }

  reset() {
    this.xFilter.reset();
    this.dxFilter.reset();
    this.lastTimeSec = null;
    this.lastRaw = null;
  }
}

export class OneEuroFilter2D {
  constructor(opts = {}) {
    this.x = new OneEuroFilter(opts);
    this.y = new OneEuroFilter(opts);
  }

  updateParams(opts) {
    this.x.updateParams(opts);
    this.y.updateParams(opts);
  }

  filter(nx, ny, timestampMs) {
    return {
      x: this.x.filter(nx, timestampMs),
      y: this.y.filter(ny, timestampMs),
    };
  }

  reset() {
    this.x.reset();
    this.y.reset();
  }
}

/**
 * Time-indexed rolling history buffer used for anti-flinch lookback.
 * Stores recent aim positions so when the thumb drops to fire,
 * we can evaluate where the player was aiming ~80-120ms earlier
 * before hand tendon recoil pulled the finger off target.
 */
export class AimHistoryBuffer {
  constructor(maxAgeMs = 400) {
    this.maxAgeMs = maxAgeMs;
    this.samples = [];
  }

  push(x, y, timestampMs) {
    this.samples.push({ x, y, t: timestampMs });
    const cutoff = timestampMs - this.maxAgeMs;
    while (this.samples.length > 2 && this.samples[0].t < cutoff) {
      this.samples.shift();
    }
  }

  /**
   * Returns interpolated aim point at (nowMs - lookbackMs).
   */
  sampleAtLookback(nowMs, lookbackMs) {
    if (this.samples.length === 0) return null;
    if (lookbackMs <= 0 || this.samples.length === 1) {
      const last = this.samples[this.samples.length - 1];
      return { x: last.x, y: last.y };
    }

    const targetT = nowMs - lookbackMs;
    if (targetT <= this.samples[0].t) {
      return { x: this.samples[0].x, y: this.samples[0].y };
    }

    for (let i = this.samples.length - 1; i >= 1; i--) {
      const b = this.samples[i];
      const a = this.samples[i - 1];
      if (targetT >= a.t && targetT <= b.t) {
        const span = Math.max(b.t - a.t, 1e-5);
        const u = (targetT - a.t) / span;
        return {
          x: a.x + (b.x - a.x) * u,
          y: a.y + (b.y - a.y) * u,
        };
      }
    }

    const last = this.samples[this.samples.length - 1];
    return { x: last.x, y: last.y };
  }

  clear() {
    this.samples.length = 0;
  }
}
