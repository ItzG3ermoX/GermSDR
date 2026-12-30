import { createIcons, icons } from 'lucide';
import { ColorMapName } from './colormap';

export interface UiElements {
  canvas: HTMLCanvasElement;
  spectrum: HTMLCanvasElement;
  freqStrip: HTMLCanvasElement;
  bandPlan: HTMLCanvasElement;
  rxPanel: HTMLElement;
  panelToggle: HTMLButtonElement;
  bwLabel: HTMLElement;
  wfCrosshair: HTMLElement;
  wfCursorFreq: HTMLElement;
  frequencyInput: HTMLInputElement;
  frequencyUnit: HTMLSelectElement;
  tuneButton: HTMLButtonElement;
  modeSegments: HTMLElement;
  bwInput: HTMLInputElement;
  lowCutInput: HTMLInputElement;
  lowCutBox: HTMLElement;
  bwRange: HTMLElement;
  bwReset: HTMLButtonElement;
  endedDialog: HTMLDialogElement;
  gainSlider: HTMLInputElement;
  gainOutput: HTMLOutputElement;
  squelchSlider: HTMLInputElement;
  squelchOutput: HTMLOutputElement;
  squelchLed: HTMLElement;
  ppmSlider: HTMLInputElement;
  ppmOutput: HTMLOutputElement;
  zoomSlider: HTMLInputElement;
  zoomOutput: HTMLOutputElement;
  volumeSlider: HTMLInputElement;
  volumeOutput: HTMLOutputElement;
  fftSelect: HTMLSelectElement;
  paletteSelect: HTMLSelectElement;
  floorSlider: HTMLInputElement;
  floorOutput: HTMLOutputElement;
  ceilingSlider: HTMLInputElement;
  ceilingOutput: HTMLOutputElement;
  autoContrast: HTMLInputElement;
  snapStep: HTMLInputElement;
  snapEnabled: HTMLInputElement;
  audioButton: HTMLButtonElement;
  sourceLabel: HTMLElement;
  notice: HTMLElement;
  freqReadout: HTMLElement;
  modeReadout: HTMLElement;
  bwReadout: HTMLElement;
  srReadout: HTMLElement;
  fftReadout: HTMLElement;
  sigReadout: HTMLElement;
  sigBar: HTMLElement;
  sigMeter: HTMLElement;
  frameReadout: HTMLElement;
  clientReadout: HTMLElement;
  dropReadout: HTMLElement;
  zoomReadout: HTMLElement;
  rtlAgcCheck: HTMLInputElement;
  biasTeeCheck: HTMLInputElement;
  directSamplingSelect: HTMLSelectElement;
  wideFilterCheck: HTMLInputElement;
  adminButton: HTMLButtonElement;
  adminHint: HTMLElement;
  loginDialog: HTMLDialogElement;
  loginForm: HTMLFormElement;
  loginInsecure: HTMLElement;
  loginPassword: HTMLInputElement;
  loginError: HTMLElement;
  loginCancel: HTMLButtonElement;
  loginSubmit: HTMLButtonElement;
  labelStrip: HTMLElement;
  bandSelect: HTMLSelectElement;
  labelButton: HTMLButtonElement;
  spectrumButton: HTMLButtonElement;
  stepRow: HTMLElement;
  pageDown: HTMLButtonElement;
  pageUp: HTMLButtonElement;
  zoomIn: HTMLButtonElement;
  zoomOut: HTMLButtonElement;
  zoomFull: HTMLButtonElement;
  zoomStation: HTMLButtonElement;
  paletteBar: HTMLElement;
  clockUtc: HTMLElement;
  clockLocal: HTMLElement;
  helpButton: HTMLButtonElement;
  helpPanel: HTMLElement;
  helpClose: HTMLButtonElement;
  labelDialog: HTMLDialogElement;
  labelForm: HTMLFormElement;
  labelInfo: HTMLElement;
  labelName: HTMLInputElement;
  labelCancel: HTMLButtonElement;
}

function byId<T extends HTMLElement>(id: string): T {
  const element = document.getElementById(id);
  if (!element) throw new Error(`missing element #${id}`);
  return element as T;
}

export function getUi(): UiElements {
  refreshIcons();
  return {
    canvas: byId<HTMLCanvasElement>('waterfall'),
    spectrum: byId<HTMLCanvasElement>('spectrum'),
    rxPanel: byId<HTMLElement>('rxPanel'),
    panelToggle: byId<HTMLButtonElement>('panelToggle'),
    bwLabel: byId<HTMLElement>('bwLabel'),
    freqStrip: byId<HTMLCanvasElement>('freqStrip'),
    bandPlan: byId<HTMLCanvasElement>('bandPlan'),
    wfCrosshair: byId<HTMLElement>('wfCrosshair'),
    wfCursorFreq: byId<HTMLElement>('wfCursorFreq'),
    frequencyInput: byId<HTMLInputElement>('frequencyInput'),
    frequencyUnit: byId<HTMLSelectElement>('frequencyUnit'),
    tuneButton: byId<HTMLButtonElement>('tuneButton'),
    modeSegments: byId<HTMLElement>('modeSegments'),
    bwInput: byId<HTMLInputElement>('bwInput'),
    lowCutInput: byId<HTMLInputElement>('lowCutInput'),
    lowCutBox: byId<HTMLElement>('lowCutBox'),
    bwRange: byId<HTMLElement>('bwRange'),
    bwReset: byId<HTMLButtonElement>('bwReset'),
    endedDialog: byId<HTMLDialogElement>('endedDialog'),
    gainSlider: byId<HTMLInputElement>('gainSlider'),
    gainOutput: byId<HTMLOutputElement>('gainOutput'),
    squelchSlider: byId<HTMLInputElement>('squelchSlider'),
    squelchOutput: byId<HTMLOutputElement>('squelchOutput'),
    squelchLed: byId<HTMLElement>('squelchLed'),
    ppmSlider: byId<HTMLInputElement>('ppmSlider'),
    ppmOutput: byId<HTMLOutputElement>('ppmOutput'),
    zoomSlider: byId<HTMLInputElement>('zoomSlider'),
    zoomOutput: byId<HTMLOutputElement>('zoomOutput'),
    volumeSlider: byId<HTMLInputElement>('volumeSlider'),
    volumeOutput: byId<HTMLOutputElement>('volumeOutput'),
    fftSelect: byId<HTMLSelectElement>('fftSelect'),
    paletteSelect: byId<HTMLSelectElement>('paletteSelect'),
    floorSlider: byId<HTMLInputElement>('floorSlider'),
    floorOutput: byId<HTMLOutputElement>('floorOutput'),
    ceilingSlider: byId<HTMLInputElement>('ceilingSlider'),
    ceilingOutput: byId<HTMLOutputElement>('ceilingOutput'),
    autoContrast: byId<HTMLInputElement>('autoContrast'),
    snapStep: byId<HTMLInputElement>('snapStep'),
    snapEnabled: byId<HTMLInputElement>('snapEnabled'),
    audioButton: byId<HTMLButtonElement>('audioButton'),
    sourceLabel: byId<HTMLElement>('sourceLabel'),
    notice: byId<HTMLElement>('notice'),
    freqReadout: byId<HTMLElement>('freqReadout'),
    modeReadout: byId<HTMLElement>('modeReadout'),
    bwReadout: byId<HTMLElement>('bwReadout'),
    srReadout: byId<HTMLElement>('srReadout'),
    fftReadout: byId<HTMLElement>('fftReadout'),
    sigReadout: byId<HTMLElement>('sigReadout'),
    sigBar: byId<HTMLElement>('sigBar'),
    sigMeter: byId<HTMLElement>('sigMeter'),
    frameReadout: byId<HTMLElement>('frameReadout'),
    clientReadout: byId<HTMLElement>('clientReadout'),
    dropReadout: byId<HTMLElement>('dropReadout'),
    zoomReadout: byId<HTMLElement>('zoomReadout'),
    rtlAgcCheck: byId<HTMLInputElement>('rtlAgcCheck'),
    biasTeeCheck: byId<HTMLInputElement>('biasTeeCheck'),
    directSamplingSelect: byId<HTMLSelectElement>('directSamplingSelect'),
    wideFilterCheck: byId<HTMLInputElement>('wideFilterCheck'),
    adminButton: byId<HTMLButtonElement>('adminButton'),
    adminHint: byId<HTMLElement>('adminHint'),
    loginDialog: byId<HTMLDialogElement>('loginDialog'),
    loginForm: byId<HTMLFormElement>('loginForm'),
    loginInsecure: byId<HTMLElement>('loginInsecure'),
    loginPassword: byId<HTMLInputElement>('loginPassword'),
    loginError: byId<HTMLElement>('loginError'),
    loginCancel: byId<HTMLButtonElement>('loginCancel'),
    loginSubmit: byId<HTMLButtonElement>('loginSubmit'),
    labelStrip: byId<HTMLElement>('labelStrip'),
    bandSelect: byId<HTMLSelectElement>('bandSelect'),
    labelButton: byId<HTMLButtonElement>('labelButton'),
    spectrumButton: byId<HTMLButtonElement>('spectrumButton'),
    stepRow: byId<HTMLElement>('stepRow'),
    pageDown: byId<HTMLButtonElement>('pageDown'),
    pageUp: byId<HTMLButtonElement>('pageUp'),
    zoomIn: byId<HTMLButtonElement>('zoomIn'),
    zoomOut: byId<HTMLButtonElement>('zoomOut'),
    zoomFull: byId<HTMLButtonElement>('zoomFull'),
    zoomStation: byId<HTMLButtonElement>('zoomStation'),
    paletteBar: byId<HTMLElement>('paletteBar'),
    clockUtc: byId<HTMLElement>('clockUtc'),
    clockLocal: byId<HTMLElement>('clockLocal'),
    helpButton: byId<HTMLButtonElement>('helpButton'),
    helpPanel: byId<HTMLElement>('helpPanel'),
    helpClose: byId<HTMLButtonElement>('helpClose'),
    labelDialog: byId<HTMLDialogElement>('labelDialog'),
    labelForm: byId<HTMLFormElement>('labelForm'),
    labelInfo: byId<HTMLElement>('labelInfo'),
    labelName: byId<HTMLInputElement>('labelName'),
    labelCancel: byId<HTMLButtonElement>('labelCancel'),
  };
}

export function refreshIcons(): void {
  createIcons({ icons });
}

export function formatFrequency(hz: number): string {
  if (hz >= 1_000_000) return `${(hz / 1_000_000).toFixed(3)} MHz`;
  if (hz >= 1_000) return `${(hz / 1_000).toFixed(1)} kHz`;
  return `${hz.toFixed(0)} Hz`;
}

export function selectedMode(root: HTMLElement): string {
  return root.querySelector<HTMLButtonElement>('button.active')?.dataset.mode ?? 'wbfm';
}

export function setMode(root: HTMLElement, mode: string): void {
  root.querySelectorAll<HTMLButtonElement>('button').forEach((button) => {
    button.classList.toggle('active', button.dataset.mode === mode);
  });
}

export function selectedPalette(select: HTMLSelectElement): ColorMapName {
  const value = select.value as ColorMapName;
  if (['spectrum', 'inferno', 'viridis', 'mono'].includes(value)) return value;
  return 'spectrum';
}

export function gainValue(slider: HTMLInputElement): string {
  return Number(slider.value) < 0 ? 'auto' : slider.value;
}
