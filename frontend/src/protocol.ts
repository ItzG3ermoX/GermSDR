export const HEADER_BYTES = 20;

export interface WaterfallFrame {
  seq: number;
  centerFreq: number;
  sampleRate: number;
  fftSize: number;
  flags: number;
  /** Encoded dBFS bins: db = byte / 255 * 200 - 160. */
  bins: Uint8Array;
}

export function parseWaterfallFrame(buffer: ArrayBuffer): WaterfallFrame {
  if (buffer.byteLength < HEADER_BYTES) {
    throw new Error(`waterfall frame too short: ${buffer.byteLength} bytes`);
  }

  const view = new DataView(buffer);
  const seq = view.getUint32(0, true);
  const centerFreq = view.getFloat64(4, true);
  const sampleRate = view.getFloat32(12, true);
  const fftSize = view.getUint16(16, true);
  const flags = view.getUint16(18, true);

  const expectedBytes = HEADER_BYTES + fftSize;
  if (buffer.byteLength < expectedBytes) {
    throw new Error(`waterfall payload short: expected ${expectedBytes}, got ${buffer.byteLength}`);
  }

  return {
    seq,
    centerFreq,
    sampleRate,
    fftSize,
    flags,
    bins: new Uint8Array(buffer, HEADER_BYTES, fftSize),
  };
}

