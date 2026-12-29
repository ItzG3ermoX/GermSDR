import { ColorMapName, makeColorMap } from './colormap';
import { binToDb } from './view-utils';

// Weight of the newest row; the rest is the previous curve.
const SMOOTHING = 0.35;

/** Live spectrum curve above the waterfall, in the same colours and dB scale. */
export class SpectrumView {
  private levels = new Float32Array(0); // dB per pixel column
  private fresh = true;
  private center = 0;
  private rate = 1;
  private lut = makeColorMap('spectrum');

  constructor(private readonly canvas: HTMLCanvasElement) {}

  setColorMap(name: ColorMapName): void {
    this.lut = makeColorMap(name);
  }

  /** Newest row, recorded at `rate` Hz around `center`. */
  push(bins: Uint8Array, center: number, rate: number): void {
    if (center !== this.center || rate !== this.rate) this.fresh = true;
    this.center = center;
    this.rate = rate;
    const width = this.canvas.width;
    if (this.levels.length !== width) {
      this.levels = new Float32Array(width);
      this.fresh = true;
    }
    for (let x = 0; x < width; x++) {
      // Strongest bin under the pixel, like the waterfall, so carriers stay sharp.
      const start = Math.floor((x * bins.length) / width);
      const end = Math.max(start + 1, Math.floor(((x + 1) * bins.length) / width));
      let peak = 0;
      for (let i = start; i < end; i++) if (bins[i] > peak) peak = bins[i];
      const db = binToDb(peak);
      this.levels[x] = this.fresh ? db : this.levels[x] + (db - this.levels[x]) * SMOOTHING;
    }
    this.fresh = false;
  }

  /** Show `rate` Hz around `center`. */
  draw(floor: number, ceiling: number, center: number, rate: number): void {
    const { canvas } = this;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const ratio = window.devicePixelRatio || 1;
    const w = Math.max(1, Math.floor(canvas.clientWidth * ratio));
    const h = Math.max(1, Math.floor(canvas.clientHeight * ratio));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    ctx.clearRect(0, 0, w, h);

    const lo = floor - 6;
    const hi = ceiling + 8;
    const yOf = (db: number): number => h - ((db - lo) / (hi - lo)) * h;

    if (this.levels.length === w && !this.fresh) {
      // The levels cover their own slice; put them where it is in the view.
      const scale = this.rate / rate;
      const left = (0.5 + (this.center - this.rate / 2 - center) / rate) * w;
      const curve = new Path2D();
      for (let x = 0; x < w; x++) curve.lineTo(left + x * scale, yOf(this.levels[x]));
      const area = new Path2D(curve);
      area.lineTo(left + (w - 1) * scale, h);
      area.lineTo(left, h);
      area.closePath();

      const gradient = ctx.createLinearGradient(0, yOf(floor), 0, yOf(ceiling));
      for (let i = 0; i <= 10; i++) {
        const c = Math.round(i * 25.5) * 4;
        gradient.addColorStop(i / 10, `rgb(${this.lut[c]}, ${this.lut[c + 1]}, ${this.lut[c + 2]})`);
      }
      ctx.globalAlpha = 0.6;
      ctx.fillStyle = gradient;
      ctx.fill(area);
      ctx.globalAlpha = 1;
      ctx.strokeStyle = '#a9dcec';
      ctx.lineWidth = ratio;
      ctx.stroke(curve);
    }

    // dB grid.
    const step = hi - lo > 70 ? 20 : 10;
    ctx.font = `${10 * ratio}px monospace`;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'bottom';
    for (let db = Math.ceil(lo / step) * step; db < hi; db += step) {
      const y = Math.round(yOf(db));
      ctx.fillStyle = 'rgba(160, 190, 205, 0.16)';
      ctx.fillRect(0, y, w, 1);
      if (y < 12 * ratio || db < floor + 6) continue; // not over the noise
      ctx.fillStyle = '#9db4c2';
      ctx.fillText(String(db), 4 * ratio, y - ratio);
    }
  }
}
