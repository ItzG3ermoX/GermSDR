// Records the sound as it comes from the server and saves it as a WAV file.
// It all stays in this browser. Volume does not matter, not even silence.

const RATE = 48_000;
const PIECE = 30 * RATE; // samples collected before they go into a Blob
export const LONGEST_SECONDS = 2 * 3_600; // about 700 MB

/** Header of a WAV file: one channel, 16 bits. */
function header(samples: number): ArrayBuffer {
  const view = new DataView(new ArrayBuffer(44));
  const text = (at: number, word: string) => [...word].forEach((c, i) => view.setUint8(at + i, c.charCodeAt(0)));
  text(0, 'RIFF');
  view.setUint32(4, 36 + 2 * samples, true);
  text(8, 'WAVEfmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // plain samples
  view.setUint16(22, 1, true); // channels
  view.setUint32(24, RATE, true);
  view.setUint32(28, 2 * RATE, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  text(36, 'data');
  view.setUint32(40, 2 * samples, true);
  return view.buffer;
}

export class Recorder {
  private readonly started = new Date();
  // Browsers may keep Blobs on the disk; long recordings do not fill the memory.
  private readonly done: Blob[] = [];
  private piece = new Int16Array(PIECE);
  private filled = 0;
  private samples = 0;

  constructor(private readonly what: string) {}

  get seconds(): number {
    return this.samples / RATE;
  }

  add(pcm: ArrayBuffer): void {
    for (const value of new Float32Array(pcm)) {
      this.piece[this.filled] = Math.max(-1, Math.min(1, value)) * 32_767;
      this.filled += 1;
      if (this.filled === PIECE) this.pack();
    }
    this.samples += pcm.byteLength / 4;
  }

  private pack(): void {
    this.done.push(new Blob([this.piece.slice(0, this.filled)]));
    this.filled = 0;
  }

  /** Downloads the file. False: nothing was received. */
  save(): boolean {
    if (!this.samples) return false;
    this.pack();
    const link = document.createElement('a');
    link.href = URL.createObjectURL(new Blob([header(this.samples), ...this.done], { type: 'audio/wav' }));
    const time = this.started.toISOString().slice(0, 19).replace('T', '_').replaceAll(':', '-');
    link.download = `germsdr_${time}_UTC_${this.what}.wav`;
    document.body.append(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(link.href), 120_000);
    return true;
  }
}
