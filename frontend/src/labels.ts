import { STATIONS, StationLabel } from './stations';

const KEY = 'germsdr.labels';
const ROW_HEIGHT = 26; // px, as in styles.css
const GAP = 3; // px between labels of one row

/** Clickable station names above the ruler, each pointing at its frequency. */
export class LabelStrip {
  private own: StationLabel[] = [];
  private all: StationLabel[] = [];
  private readonly shown = new Map<StationLabel, HTMLButtonElement>();
  private readonly widths = new Map<StationLabel, number>();
  private drawn = '';

  constructor(private readonly root: HTMLElement) {
    try {
      const saved: unknown = JSON.parse(localStorage.getItem(KEY) ?? '[]');
      if (Array.isArray(saved)) {
        this.own = saved.filter((l) => Number.isFinite(l?.freq) && typeof l.name === 'string'
          && typeof l.mode === 'string').map(({ freq, name, mode }) => ({ freq, name, mode, kind: 'own' }));
      }
    } catch {
      // Storage blocked or damaged: start without own labels.
    }
    this.merge();
  }

  /** The user's own label at this frequency. */
  ownAt(freq: number): StationLabel | undefined {
    return this.own.find((l) => Math.abs(l.freq - freq) < 500);
  }

  /** False if the browser does not let us remember it. */
  add(freq: number, name: string, mode: string): boolean {
    this.own.push({ freq, name, mode, kind: 'own' });
    return this.save();
  }

  remove(label: StationLabel): void {
    this.own = this.own.filter((l) => l !== label);
    this.save();
  }

  labelOf(target: EventTarget | null): StationLabel | undefined {
    const button = target instanceof Element ? target.closest('button') : null;
    for (const [label, element] of this.shown) if (element === button) return label;
    return undefined;
  }

  /** Show the labels between start and end (Hz). Cheap when nothing moved. */
  update(start: number, end: number): void {
    const width = this.root.clientWidth;
    const rows = Math.max(1, Math.floor(this.root.clientHeight / ROW_HEIGHT));
    const key = `${start}|${end}|${width}|${rows}`;
    if (key === this.drawn) return;
    this.drawn = key;

    const visible = this.all.filter((l) => l.freq >= start && l.freq <= end);
    for (const [label, element] of this.shown) {
      if (!visible.includes(label)) {
        element.remove();
        this.shown.delete(label);
      }
    }
    for (const label of visible) if (!this.shown.has(label)) this.create(label);

    // Own labels get a place first; the rest fills what is left. A label that
    // does not fit appears after zooming in.
    const taken: [number, number][][] = Array.from({ length: rows }, () => []);
    const ownFirst = [...visible].sort((a, b) => Number(b.kind === 'own') - Number(a.kind === 'own'));
    for (const label of ownFirst) {
      const element = this.shown.get(label)!;
      const w = this.widths.get(label) ?? element.offsetWidth;
      this.widths.set(label, w);
      const x = ((label.freq - start) / (end - start)) * width;
      const row = x + w > width + w / 2 ? -1
        : taken.findIndex((spans) => spans.every(([a, b]) => x + w + GAP <= a || x >= b + GAP));
      element.hidden = row < 0;
      if (row < 0) continue;
      taken[row].push([x, x + w]);
      element.dataset.row = String(row);
      element.style.transform = `translateX(${x}px)`;
    }
  }

  private create(label: StationLabel): void {
    const element = document.createElement('button');
    element.type = 'button';
    element.className = `station ${label.kind}`;
    element.textContent = label.name;
    const mhz = (label.freq / 1e6).toFixed(6).replace(/0{1,3}$/, '');
    element.title = [`${mhz} MHz ${label.mode.toUpperCase()}`, label.info].filter(Boolean).join(' · ');
    this.root.append(element);
    this.shown.set(label, element);
  }

  private merge(): void {
    this.all = [...STATIONS, ...this.own].sort((a, b) => a.freq - b.freq);
    this.drawn = '';
  }

  private save(): boolean {
    this.merge();
    try {
      localStorage.setItem(KEY, JSON.stringify(this.own));
      return true;
    } catch {
      return false;
    }
  }
}
