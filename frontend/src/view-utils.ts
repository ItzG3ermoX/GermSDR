// Pure view helpers extracted from main.ts: zoom-slider mapping and
// signal-aware auto contrast. No DOM access here so they are unit-testable
// and reusable by any future view (e.g. a second waterfall pane).

export const ZOOM_SLIDER_MAX = 600; // log2(64) * 100, must match index.html max
export const MAX_ZOOM = 64;

export function sliderToZoom(pos: number): number {
  const frac = pos / ZOOM_SLIDER_MAX; // 0..1
  return Math.pow(2, frac * Math.log2(MAX_ZOOM));
}

export function zoomToSlider(zoom: number): number {
  const frac = Math.log2(zoom) / Math.log2(MAX_ZOOM);
  return Math.round(frac * ZOOM_SLIDER_MAX);
}

// Wire-format encoding shared with backend/protocol.py: each waterfall bin is
// a uint8 where db = byte / 255 * 200 - 160.
export const WATERFALL_MIN_DB = -160;
export const WATERFALL_SPAN_DB = 200;

export function binToDb(byte: number): number {
  return (byte / 255) * WATERFALL_SPAN_DB + WATERFALL_MIN_DB;
}

// Signal-aware auto contrast using distribution percentiles instead of raw
// min/max. A single deep FFT null (very low min) or one huge carrier (max)
// otherwise drags the whole scale so the noise floor maps to bright
// orange/white when zoomed in (narrow bins compress the dynamic range).
//
// Anchor the floor a fixed fraction below the MEDIAN bin (the noise floor in
// most views) and the ceiling at the ~99.8th percentile (strong signals).
// This keeps the noise floor at a consistent dark-blue palette position at
// every zoom level while strong carriers still saturate near white.
export function computeAutoContrast(bins: Uint8Array): { floor: number; ceiling: number } {
  if (bins.length === 0) return { floor: -110, ceiling: -25 };
  const hist = new Uint32Array(256);
  for (let i = 0; i < bins.length; i++) hist[bins[i]]++;
  const percentileByte = (q: number): number => {
    const target = q * bins.length;
    let acc = 0;
    for (let i = 0; i < 256; i++) {
      acc += hist[i];
      if (acc >= target) return i;
    }
    return 255;
  };
  const medDb = binToDb(percentileByte(0.5));
  const hiDb = binToDb(percentileByte(0.999));
  // Clip the lower half of the distribution (noise floor) to the dark end of
  // the palette and stretch the upper tail up to the strongest signals. This
  // makes even dense wideband signals (FM zoomed inside the occupied band)
  // read as a dark background with bright peaks instead of a full-screen
  // rainbow of noise bins.
  // Minimum 24 dB span: dense wideband signals (e.g. a zoomed FM station)
  // have a narrow per-bin dynamic range; without a floor span they would map
  // across the whole rainbow palette as noisy static. Stretching them over at
  // least 24 dB keeps typical bins in the dark-blue/cyan range and only true
  // peaks reach red/white.
  let floor = Math.round(medDb + 0.5);
  let ceiling = Math.round(Math.max(hiDb, floor + 24));
  floor = Math.max(-140, Math.min(floor, -20));
  ceiling = Math.max(floor + 6, Math.min(ceiling, 0));
  return { floor, ceiling };
}
