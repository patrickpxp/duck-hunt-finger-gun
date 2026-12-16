# Finger-Gun Duck Hunt Prototype

A minimal browser prototype for testing **webcam finger-gun aiming and trigger reliability** before building full Duck Hunt game mechanics.

## Live Demo

Try it directly in your browser (runs 100% locally via WebGL2/WASM — no video leaves your device):

👉 **[Launch Finger-Gun Prototype](https://patrickpxp.github.io/duck-hunt-finger-gun/)**

## Local Quick Start

Webcams require `localhost` (or HTTPS). Start the zero-dependency local server:

```bash
node server.mjs
```

Then open **http://localhost:8080** in Chrome, Edge, Firefox, or Safari and click **Enable Webcam & Start**.

## Controls & Shortcuts

- **Aim:** Point at the screen with a finger gun (index finger extended, other fingers curled).
- **Shoot (optional test):** Cock your thumb up until `ARMED`, then drop your thumb onto your index knuckle.
- **`H`**: Toggle HUD controls
- **`V`**: Cycle camera preview size (Large / Huge / Compact)
- **`C`**: Toggle mirrored camera preview
- **`R`**: Clear shot markers
