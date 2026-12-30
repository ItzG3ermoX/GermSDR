import { setUpAdminPanel } from './admin-panel';
import { setUpDecoders } from './decoder';
import { LONGEST_SECONDS, Recorder } from './recorder';
import './styles.css';
import { WaterfallRenderer } from './waterfall';
import { SpectrumView } from './spectrum';
import { LabelStrip } from './labels';
import { BAND_CHOICES, StationLabel, tuningSteps } from './stations';
import { makeColorMap } from './colormap';
import { bandsInRange, BAND_COLORS } from './bandplan';
import { CLIENT_ID, connectAudio, connectWaterfall, AudioClient, WaterfallClient } from './ws-client';
import {
  formatFrequency,
  gainValue,
  getUi,
  refreshIcons,
  selectedMode,
  selectedPalette,
  setMode,
} from './ui';
import {
  binToDb,
  computeAutoContrast,
  FrequencyUnit,
  frequencyToText,
  niceStep,
  parseFrequency,
  sliderToZoom,
  zoomToSlider,
} from './view-utils';

interface ApiStatus {
  instance_id?: string;
  admin?: boolean;
  can_move_band?: boolean;
  locator?: string;
  login_available?: boolean;
  source: string;
  running: boolean;
  ring_depth: number;
  dropped_blocks: number;
  waterfall_clients: number;
  audio_clients: number;
  total_clients?: number;
  shared_tuner?: boolean;
  max_gain?: number;
  device_info?: { tuner_gain?: number };
  config: {
    center_freq: number;
    sample_rate: number;
    gain: string;
    mode: string;
    ppm: number;
    fft_size: number;
    demod_bw: number;
    squelch: number;
    rtl_agc: boolean;
    bias_tee: boolean;
    direct_sampling: number;
    wide_filter?: boolean;
  };
  tuned_freq: number;
  tune_offset: number;
  signal_strength_db: number;
  squelch_open: boolean;
}

// REST calls carry the same per-page client id as the WebSockets so the server
// keeps this browser's listening settings (offset/mode/bandwidth/squelch)
// separate from other connected clients.
function clientApi(path: string): string {
  return `${path}?cid=${encodeURIComponent(CLIENT_ID)}`;
}

const ui = getUi();
const spectrum = new SpectrumView(ui.spectrum);
const labels = new LabelStrip(ui.labelStrip);

const DEFAULT_FREQ_HZ = 100_800_000; // until the first status reply
const FREQ_MIN_HZ = 500_000;
const FREQ_MAX_HZ = 1_750_000_000;
let renderer: WaterfallRenderer | undefined;
let currentFft = Number(ui.fftSelect.value);
let audio: AudioClient | undefined;
let audioStarting = false;
let waterfallClient: WaterfallClient | undefined;
let gainNode: GainNode | undefined;
let frameCount = 0;
let lastFpsAt = performance.now();
// What is on screen: `rate` Hz around `center`. It moves at once with a drag or
// zoom; the server's rows follow a moment later and are drawn where they belong.
const view = { center: DEFAULT_FREQ_HZ, rate: 2_400_000 };
// Until then the view is ours. Afterwards it follows the server, which also
// moves it (tuning out of the window, another admin changing the band).
let viewHeldUntil = 0;
function holdView(milliseconds: number): void {
  viewHeldUntil = performance.now() + milliseconds;
}
// Shared hardware front-end geometry (from /api/status + /api/tune) used to
// convert a cursor-anchored zoom into an absolute pan fraction.
let lastHardwareCenter = DEFAULT_FREQ_HZ;
let lastHardwareRate = 2_400_000;
let lastBins: Uint8Array | null = null;
let lastBinsCenter = 0;
let lastBinsRate = 1;

// Auto contrast + tuned-freq state live in view-utils / below.
// The absolute frequency we are actually listening to. With click-to-tune the
// waterfall band does NOT recentre on it -- the demodulator follows it inside
// the captured band -- so the tuned frequency can sit off-centre on screen.
let tunedFreq = DEFAULT_FREQ_HZ;

/** Nearest view centre that keeps the window inside the received band. */
function clampToBand(center: number): number {
  const room = Math.max(0, (lastHardwareRate - view.rate) / 2);
  return Math.min(lastHardwareCenter + room, Math.max(lastHardwareCenter - room, center));
}

// Zoom around the cursor. Without one (slider, keys) the tuned station keeps
// its place on screen, or the middle does if the station is not visible.
let viewSendTimer: number | undefined;
function zoomView(zoom: number, anchorX?: number): void {
  const tunedX = freqToCanvasX(tunedFreq);
  const x = anchorX ?? (tunedX >= 0 && tunedX <= 1 ? tunedX : 0.5);
  const freq = canvasXToFreq(x);
  view.rate = lastHardwareRate / zoom;
  view.center = clampToBand(freq - (x - 0.5) * view.rate);
  holdView(1500);
  // A spin of the wheel fires many events: tell the server a few times a second.
  if (viewSendTimer) return;
  viewSendTimer = window.setTimeout(() => {
    viewSendTimer = undefined;
    const pan = 0.5 + (view.center - lastHardwareCenter) / lastHardwareRate;
    waterfallClient?.setView(renderer?.zoom ?? 1, pan);
  }, 80);
}

function ensureRenderer(fftSize: number): WaterfallRenderer {
  if (!renderer || fftSize !== currentFft) {
    const previous = renderer;
    previous?.destroy();
    currentFft = fftSize;
    renderer = new WaterfallRenderer(ui.canvas, fftSize);
    if (previous) {
      // The server keeps the view across an FFT-size change; so must we.
      renderer.zoom = previous.zoom;
    }
    renderer.setColorMap(selectedPalette(ui.paletteSelect));
    renderer.onViewChange = zoomView;
    // When the wheel or pinch changes zoom, mirror it onto the slider so the
    // slider and the mouse-wheel zoom are always showing the same value.
    renderer.onZoomChange = syncZoomSlider;
    syncZoomSlider(renderer.zoom);
  }
  return renderer;
}

// Zoom slider mapping lives in view-utils (log2 scale, shared with wheel).
// Push a zoom value onto the slider + its readout WITHOUT firing setZoom again
// (the value is already applied). Used by onZoomChange (wheel/pinch).
function syncZoomSlider(zoom: number): void {
  ui.zoomSlider.value = String(zoomToSlider(zoom));
  ui.zoomOutput.textContent = `${zoom.toFixed(1)}x`;
}

// Europe (Region 1) FM broadcast band. Channels sit on a 100 kHz raster
// (87.5, 87.6, ... 108.0 MHz), so snapping only makes sense in here.
const FM_BAND_LO = 87_500_000;
const FM_BAND_HI = 108_000_000;
const FM_RASTER_HZ = 100_000; // 0.1 MHz

// Snap a frequency to the FM 100 kHz raster, but ONLY when it falls inside the
// FM broadcast band. Outside the FM band (ham, AM, airband, ...) snapping to a
// 0.1 MHz grid is wrong, so we leave the frequency exactly as picked. The UI
// checkbox can force-disable snapping entirely; its step field overrides the
// raster when set.
function snapFreq(hz: number): number {
  if (!ui.snapEnabled.checked) return Math.round(hz);

  const inFmBand = hz >= FM_BAND_LO && hz <= FM_BAND_HI;
  if (!inFmBand) return Math.round(hz);

  // The UI step field overrides the default 100 kHz raster when set to a
  // positive value; an explicit 0 means "no snap"; a blank/invalid field
  // falls back to the FM raster.
  const raw = ui.snapStep.value.trim();
  if (raw === "") return Math.round(hz / FM_RASTER_HZ) * FM_RASTER_HZ;
  const override = Number(raw) * 1_000_000;
  if (!Number.isFinite(override) || override <= 0) {
    return Math.round(hz); // step set to 0 explicitly means "no snap"
  }
  return Math.round(hz / override) * override;
}

// Arrow-key step: the snap step while snapping is on, otherwise 1 kHz.
function nudgeStepHz(): number {
  const step = Number(ui.snapStep.value.trim()) * 1_000_000;
  return ui.snapEnabled.checked && Number.isFinite(step) && step > 0 ? step : 1000;
}

interface TuneResponse {
  ok: boolean;
  config: {
    center_freq: number;
    sample_rate: number;
    mode: string;
    demod_bw: number;
    fft_size: number;
  };
  tuned_freq: number;
  tune_offset: number;
  recentered: boolean;
}

// Number of tune requests started / still running. A status reply requested
// before (or during) a tune describes the old state and must not overwrite the
// controls: the next tune would send that old mode/frequency back.
let tuneCount = 0;
let tunesInFlight = 0;

// Errors get their own box: the source label is rewritten by every status poll.
let noticeTimer: number | undefined;
function showNotice(message: string, good = false): void {
  ui.notice.textContent = message;
  ui.notice.classList.toggle('good', good);
  ui.notice.hidden = false;
  window.clearTimeout(noticeTimer);
  noticeTimer = window.setTimeout(() => {
    ui.notice.hidden = true;
  }, good ? 2500 : 8000);
}

// FastAPI sends {"detail": "text"} or {"detail": [{"loc": [...], "msg": "text"}]}.
function serverErrorText(body: string, status: number): string {
  try {
    const { detail } = JSON.parse(body) as { detail?: unknown };
    if (typeof detail === 'string') return detail;
    if (Array.isArray(detail) && detail.length > 0) {
      const { loc, msg } = detail[0] as { loc?: unknown[]; msg?: string };
      if (msg) return `${loc?.at(-1) ?? 'request'}: ${msg}`;
    }
  } catch {
    // Not JSON (e.g. a proxy error page).
  }
  return `Server error ${status}`;
}

interface TuneChanges {
  freq?: number;
  mode?: string;
  gain?: string;
  fft_size?: number;
  demod_bw?: number;
  low_cut?: number;
  squelch?: number;
  ppm?: number;
  rtl_agc?: boolean;
  bias_tee?: boolean;
  direct_sampling?: number;
  wide_filter?: boolean;
}

// The server understood the request and refused it; asking again is pointless.
class RefusedError extends Error {}

// The passband, in Hz. Only USB and LSB have a low cut.
let bandwidth = 15_000;
let lowCut = 0;
let lowCutKnown = false; // the Rust server has none

function passbandChanges(): TuneChanges {
  return lowCutKnown ? { demod_bw: bandwidth, low_cut: lowCut } : { demod_bw: bandwidth };
}

// What a restarted server has to be told again. Only the admin may set the
// shared receiver; a listener gets the station back if it is in the band.
function settingsToRestore(status: ApiStatus): TuneChanges {
  const { center_freq: center, sample_rate: rate } = status.config;
  const listening: TuneChanges = {
    mode: selectedMode(ui.modeSegments),
    ...passbandChanges(),
    squelch: Number(ui.squelchSlider.value),
  };
  if (status.can_move_band || Math.abs(tunedFreq - center) <= 0.45 * rate) {
    listening.freq = Math.round(tunedFreq);
  }
  if (!status.admin) return listening;
  return {
    ...listening,
    gain: gainValue(ui.gainSlider),
    fft_size: Number(ui.fftSelect.value),
    ppm: Number(ui.ppmSlider.value),
    rtl_agc: ui.rtlAgcCheck.checked,
    bias_tee: ui.biasTeeCheck.checked,
    direct_sampling: Number(ui.directSamplingSelect.value),
    wide_filter: ui.wideFilterCheck.checked,
  };
}

// Send ONLY what the user just changed. The tuner is shared: sending every
// control would put back this page's outdated gain, PPM or Bias-T over a change
// another listener made a moment ago.
async function tune(changes: TuneChanges): Promise<void> {
  tuneCount += 1;
  tunesInFlight += 1;
  try {
    await sendTune(changes);
  } finally {
    tunesInFlight -= 1;
  }
}

async function sendTune(changes: TuneChanges): Promise<void> {
  const oldTunedFreq = tunedFreq;
  const zoom = renderer?.zoom ?? 1;
  // Optimistic update: move the marker and show the value immediately.
  if (changes.freq !== undefined) {
    editingFrequency = false;
    tunedFreq = changes.freq;
    showFrequency();
  }

  let response: Response;
  try {
    response = await fetch(clientApi('/api/tune'), {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(changes),
    });
  } catch (error) {
    // Network failure: roll back the optimistic input/marker like a rejected
    // tune so callers can surface the error.
    tunedFreq = oldTunedFreq;
    showFrequency();
    throw new Error(
      `tune request failed: ${error instanceof Error ? error.message : String(error)}`,
    );
  }

  if (!response.ok) {
    // Go back so the UI never shows a value the server rejected.
    tunedFreq = oldTunedFreq;
    showFrequency();
    throw new RefusedError(serverErrorText(await response.text(), response.status));
  }

  // The backend decides whether this was an in-band retune (just move the
  // listening point, waterfall stays put) or an out-of-band hardware retune
  // (band recentres on the new frequency). Either way it tells us the actual
  // tuned frequency, which is what we mark and zoom around.
  const result = (await response.json()) as TuneResponse;
  // Keep a newer frequency set while this request was on its way.
  if (changes.freq === undefined || tunedFreq === changes.freq) tunedFreq = result.tuned_freq;
  showFrequency();
  lastHardwareCenter = result.config.center_freq;
  lastHardwareRate = result.config.sample_rate;

  // In the band the window stays where the user left it (the server moves it
  // only if the station left it). If the band moved, show the new station.
  if (result.recentered) {
    view.center = clampToBand(tunedFreq);
    holdView(1500);
    const pan = 0.5 + (view.center - lastHardwareCenter) / lastHardwareRate;
    waterfallClient?.setView(zoom, pan);
  }

  const cfg = result.config;
  ui.modeReadout.textContent = cfg.mode.toUpperCase();
  adoptPassband(cfg);
  ui.fftReadout.textContent = `${cfg.fft_size} FFT`;
}

// Fire-and-forget tune used by sliders/checkboxes: surfaces failures in the
// status label instead of leaving an unhandled promise rejection.
function safeTune(changes: TuneChanges): void {
  void tune(changes).catch((error: unknown) => {
    showNotice(error instanceof Error ? error.message : 'tune failed');
    // Put refused controls back to what the server really uses.
    void refreshStatus();
  });
}

// For frequencies that change quickly (marker drag, digit wheel): one request at
// a time and always the newest value, so an older one cannot arrive last.
let nextQuick: TuneChanges = {};
let tuningQuickly = false;
async function tuneQuickly(changes: TuneChanges = { freq: tunedFreq }): Promise<void> {
  nextQuick = { ...nextQuick, ...changes };
  if (tuningQuickly) return;
  tuningQuickly = true;
  try {
    while (Object.keys(nextQuick).length) {
      const now = nextQuick;
      nextQuick = {};
      await tune(now);
    }
  } catch (error) {
    nextQuick = {};
    showNotice(error instanceof Error ? error.message : 'tune failed');
    void refreshStatus();
  } finally {
    tuningQuickly = false;
  }
}

// Bandwidth presets per mode (kHz)
const BW_PRESETS: Record<string, { min: number; max: number; step: number; default: number }> = {
  wbfm: { min: 5, max: 15, step: 1, default: 15 },
  nfm:  { min: 6, max: 25, step: 0.5, default: 12.5 },
  am:   { min: 1, max: 20, step: 0.5, default: 5 },
  usb:  { min: 0.2, max: 8, step: 0.1, default: 3 },
  lsb:  { min: 0.2, max: 8, step: 0.1, default: 3 },
  cw:   { min: 0.05, max: 2, step: 0.05, default: 0.5 },
};

const isSsb = (mode: string): boolean => mode === 'usb' || mode === 'lsb';
const inHz = (khz: number): number => Math.round(khz * 1000);

function bandwidthText(hz: number): string {
  return hz < 1000 ? `${hz} Hz` : `${Number((hz / 1000).toFixed(2))} kHz`;
}

/** Same limits as on the server. */
function setPassband(width: number, low: number): void {
  const mode = selectedMode(ui.modeSegments);
  const preset = BW_PRESETS[mode] ?? BW_PRESETS.am;
  const min = inHz(preset.min);
  const max = inHz(preset.max);
  lowCut = isSsb(mode) && lowCutKnown ? Math.round(Math.max(0, Math.min(max - min, low))) : 0;
  bandwidth = Math.round(Math.max(min, Math.min(max - lowCut, width)));
  showPassband();
}

function showPassband(): void {
  const mode = selectedMode(ui.modeSegments);
  const preset = BW_PRESETS[mode] ?? BW_PRESETS.am;
  const range = lowCut > 0 ? `${lowCut}–${lowCut + bandwidth} Hz` : bandwidthText(bandwidth);
  ui.bwReadout.textContent = range;
  // Wide FM always takes the whole ~200 kHz channel; this cuts the sound.
  ui.bwLabel.textContent = mode === 'wbfm' ? 'Sound' : 'Width';
  ui.bwRange.textContent = `${bandwidthText(inHz(preset.min))} to ${bandwidthText(inHz(preset.max))}`;
  ui.lowCutBox.hidden = !(isSsb(mode) && lowCutKnown);
  if (document.activeElement !== ui.bwInput) ui.bwInput.value = String(bandwidth / 1000);
  if (document.activeElement !== ui.lowCutInput) ui.lowCutInput.value = String(lowCut);
}

/** Take over what the server uses, unless the user is just changing it. */
function adoptPassband(config: { demod_bw: number; low_cut?: number }): void {
  if (press?.edge || nextQuick.demod_bw !== undefined) return;
  lowCutKnown = config.low_cut !== undefined;
  if (config.demod_bw > 0) {
    bandwidth = config.demod_bw;
    lowCut = config.low_cut ?? 0;
  }
  showPassband();
}

// Signal strength display helpers
function updateSignalMeter(signalDb: number, squelchOpen: boolean): void {
  // The server measures the channel only while somebody listens to it.
  const measured = signalDb > -159;
  const clamped = Math.max(-120, Math.min(-20, signalDb));
  ui.sigBar.style.clipPath = `inset(0 ${measured ? -20 - clamped : 100}% 0 0)`;
  ui.sigReadout.textContent = measured ? `${signalDb.toFixed(1)} dBFS` : '–';
  if (Number(ui.squelchSlider.value) <= -150) {
    ui.squelchLed.textContent = '●';
    ui.squelchLed.style.color = '#5a7070';
    ui.squelchLed.title = 'Squelch off';
  } else if (squelchOpen) {
    ui.squelchLed.textContent = '●';
    ui.squelchLed.style.color = '#26d6b0';
    ui.squelchLed.title = 'Squelch open (signal)';
  } else {
    ui.squelchLed.textContent = '●';
    ui.squelchLed.style.color = '#ff5a3d';
    ui.squelchLed.title = 'Squelch closed (muted)';
  }
}

let serverInstance: string | undefined;
let restoring = false;

let ended = false;
function showEnded(code: number, text: string): void {
  if (ended) return;
  ended = true;
  waterfallClient?.close();
  if (audio) ui.audioButton.click();
  document.querySelectorAll<HTMLDialogElement>('dialog[open]').forEach((dialog) => dialog.close());
  document.getElementById('endedText')!.textContent = text || 'The admin ended your session';
  document.getElementById('endedReload')!.hidden = code === 4003;
  ui.endedDialog.showModal();
}
window.addEventListener('germsdr-ended', (event) => {
  const { code, text } = (event as CustomEvent<{ code: number; text: string }>).detail;
  showEnded(code, text);
});
ui.endedDialog.addEventListener('cancel', (event) => event.preventDefault());
document.getElementById('endedReload')!.addEventListener('click', () => location.reload());

async function refreshStatus(): Promise<void> {
  if (ended) return;
  const tunesBefore = tuneCount;
  let response: Response;
  try {
    response = await fetch(clientApi('/api/status'));
  } catch {
    // Server unreachable / restarting: poll again on the next interval.
    return;
  }
  if (response.status === 403) {
    // In case a proxy on the way hides why the connection was closed.
    const refusal = (await response.json().catch(() => ({}))) as { ended?: number; detail?: string };
    if (refusal.ended) showEnded(refusal.ended, refusal.detail ?? '');
  }
  if (!response.ok) return;
  let status: ApiStatus;
  try {
    status = (await response.json()) as ApiStatus;
  } catch {
    return;
  }
  if (restoring || tunesInFlight > 0 || tuneCount !== tunesBefore) return;
  if (serverInstance !== undefined && status.instance_id !== serverInstance) {
    // The server restarted and forgot this browser. The controls still show
    // the user's settings: send them back instead of adopting the defaults.
    restoring = true;
    try {
      await tune(settingsToRestore(status));
      serverInstance = status.instance_id;
    } catch (error) {
      // Not ready yet: try again on the next poll. Refused: accept its state.
      if (error instanceof RefusedError) serverInstance = status.instance_id;
    } finally {
      restoring = false;
    }
    return;
  }
  serverInstance = status.instance_id;
  ui.sourceLabel.textContent = status.running ? status.source : 'stopped';
  lastHardwareCenter = status.config.center_freq;
  lastHardwareRate = status.config.sample_rate;
  const total = status.total_clients ?? status.waterfall_clients + status.audio_clients;
  const shared = (status.shared_tuner ?? true) && total > 1;
  ui.clientReadout.textContent = `${total} online`;
  ui.clientReadout.title = shared
    ? 'Shared RF front-end (hardware centre/rate/gain); each browser has its own listening controls'
    : 'Single client';
  ui.dropReadout.textContent = `${status.dropped_blocks} drops`;
  // Keep the local tuned frequency in sync with the server (it's authoritative
  // for the listening point, which may differ from the band centre).
  if (typeof status.tuned_freq === 'number') tunedFreq = status.tuned_freq;
  // Shows the tuned frequency, not the band centre; keeps a draft being typed.
  showFrequency();
  ui.modeReadout.textContent = status.config.mode.toUpperCase();
  // Sample rate readout
  const sr = status.config.sample_rate || 0;
  ui.srReadout.textContent = sr >= 1_000_000 ? `${(sr / 1_000_000).toFixed(1)} MHz` : sr >= 1_000 ? `${(sr / 1_000).toFixed(0)} kHz` : `${sr} Hz`;
  ui.fftReadout.textContent = `${status.config.fft_size} FFT`;
  ui.fftSelect.value = String(status.config.fft_size);
  setMode(ui.modeSegments, status.config.mode);
  // Don't fight a slider the user is currently dragging.
  if (!isDraggingSlider(ui.gainSlider)) {
    ui.gainSlider.max = String(status.max_gain ?? 49);
    ui.gainSlider.value = status.config.gain === 'auto' ? '-1' : status.config.gain;
const { gain } = status.config;
    const automatic = gain === '-1' || gain === 'auto';
    const chosen = status.device_info?.tuner_gain;
    ui.gainOutput.textContent = !automatic ? gain : chosen === undefined ? 'auto' : `auto · ${chosen}`;
  }
  adoptPassband(status.config);
  // Squelch slider
  const squelchVal = typeof status.config.squelch === 'number' ? status.config.squelch : -160;
  if (!isDraggingSlider(ui.squelchSlider)) {
    ui.squelchSlider.value = String(squelchVal);
    ui.squelchOutput.textContent = squelchVal <= -150 ? 'off' : `${squelchVal.toFixed(0)} dBFS`;
  }
  // Signal strength
  const sigDb = typeof status.signal_strength_db === 'number' ? status.signal_strength_db : -160;
  const sqOpen = status.squelch_open !== false;
  updateSignalMeter(sigDb, sqOpen);
  // PPM
  const ppm = typeof status.config.ppm === 'number' ? status.config.ppm : 0;
  if (!isDraggingSlider(ui.ppmSlider)) {
    ui.ppmSlider.value = String(ppm);
    ui.ppmOutput.textContent = ppm === 0 ? '0' : `${ppm > 0 ? '+' : ''}${ppm}`;
  }
  // RTL AGC / Bias-T / Direct sampling
  const isRtl = status.source !== 'rsp1';
  ui.rtlAgcCheck.closest('label')!.hidden = !isRtl;
  ui.directSamplingSelect.closest('label')!.hidden = !isRtl;
  ui.rtlAgcCheck.checked = !!status.config.rtl_agc;
  ui.biasTeeCheck.checked = !!status.config.bias_tee;
  ui.directSamplingSelect.value = String(status.config.direct_sampling || 0);
  ui.wideFilterCheck.checked = !!status.config.wide_filter;
  canMoveBand = !!status.can_move_band;
  showAdminState(!!status.admin, !!status.login_available);
  decoders?.setHome(status.locator ?? '');
  adminPanel?.show(!!status.admin && status.locator !== undefined);
}

// Shared receiver settings. The server enforces this; disabling them only shows
// a listener what is out of reach.
let isAdmin = false;
let decoders: ReturnType<typeof setUpDecoders> | undefined;
let adminPanel: ReturnType<typeof setUpAdminPanel> | undefined;
let canMoveBand = false;
function showAdminState(admin: boolean, loginAvailable: boolean): void {
  if (admin !== isAdmin) decoders?.refresh(); // some decoders are for the admin only
  isAdmin = admin;
  const adminControls = [
    ui.gainSlider, ui.ppmSlider, ui.fftSelect, ui.rtlAgcCheck, ui.biasTeeCheck,
    ui.directSamplingSelect, ui.wideFilterCheck,
  ];
  for (const control of adminControls) control.disabled = !admin;
  ui.adminButton.hidden = !loginAvailable;
  ui.adminButton.textContent = admin ? 'Log out' : 'Log in';
  ui.adminHint.hidden = admin;
  ui.adminHint.textContent = loginAvailable
    ? 'Gain, PPM, FFT size and hardware options are set by the admin.'
    : 'Receiver settings are locked. Set SDR_ADMIN_PASSWORD on the server, or open it there as http://localhost.';
}

async function postJson(path: string, body: unknown): Promise<void> {
  const response = await fetch(path, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!response.ok) throw new Error(serverErrorText(await response.text(), response.status));
}

function showLoginError(message: string): void {
  ui.loginError.textContent = message;
  ui.loginError.hidden = message === '';
}

ui.adminButton.addEventListener('click', () => {
  if (isAdmin) {
    void postJson('/api/logout', {})
      .then(() => waterfallClient?.reconnect())
      .then(refreshStatus)
      .catch((error: unknown) => showNotice(error instanceof Error ? error.message : 'logout failed'));
    return;
  }
  showLoginError('');
  ui.loginPassword.value = '';
  ui.loginInsecure.hidden = window.isSecureContext;
  ui.loginDialog.showModal();
  ui.loginPassword.focus();
});
ui.loginCancel.addEventListener('click', () => ui.loginDialog.close());
ui.loginForm.addEventListener('submit', (event) => {
  event.preventDefault();
  ui.loginSubmit.disabled = true;
  showLoginError('');
  postJson('/api/login', { password: ui.loginPassword.value })
    .then(() => {
      ui.loginDialog.close();
      waterfallClient?.reconnect();
      return refreshStatus();
    })
    .catch((error: unknown) => showLoginError(error instanceof Error ? error.message : 'login failed'))
    .finally(() => {
      ui.loginPassword.value = '';
      ui.loginSubmit.disabled = false;
    });
});

function isDraggingSlider(slider: HTMLInputElement): boolean {
  return slider.matches(':active');
}

function updateRangeOutputs(): void {
  ui.gainOutput.textContent = gainValue(ui.gainSlider);
  ui.floorOutput.textContent = ui.floorSlider.value;
  ui.ceilingOutput.textContent = ui.ceilingSlider.value;
}

function updateVolumeOutput(): void {
  const vol = Number(ui.volumeSlider.value);
  ui.volumeOutput.textContent = `${Math.round(vol * 100)}%`;
  if (gainNode) gainNode.gain.value = vol;
}

waterfallClient = connectWaterfall(
  (frame) => {
    const { centerFreq, sampleRate } = frame;
    ensureRenderer(frame.fftSize).pushRow(frame.bins, centerFreq, sampleRate);
    if (!ui.spectrum.hidden) spectrum.push(frame.bins, centerFreq, sampleRate);
    lastBinsCenter = centerFreq;
    lastBinsRate = sampleRate;
    const arrived = Math.abs(centerFreq - view.center) < 0.002 * view.rate
      && Math.abs(sampleRate - view.rate) < 0.01 * view.rate;
    if (!dragging && (arrived || performance.now() > viewHeldUntil)) {
      view.center = centerFreq;
      view.rate = sampleRate;
      viewHeldUntil = 0;
    }
    lastBins = frame.bins;

    // Auto contrast: follow the signal distribution, smoothly (updating the
    // sliders every row made the whole waterfall flicker as noise stats
    // wobbled). Only while the user isn't dragging either slider.
    if (ui.autoContrast.checked && !isDraggingSlider(ui.floorSlider) && !isDraggingSlider(ui.ceilingSlider)) {
      applyAutoContrast(frame.bins, false);
    }

    // Do NOT overwrite the tuned freq readout with the slice center every frame.
    // The main readout should reflect the demod tuned point (updated via tune response + status poll).
    // The visible range is shown in the freq strip / bandplan using canvasXToFreq.
    ui.fftReadout.textContent = `${frame.fftSize} FFT`;
  },
  (state) => {
    ui.sourceLabel.textContent = state;
  },
);

// Normalised canvas X (0..1, left..right) to absolute frequency and back.
function canvasXToFreq(x01: number): number {
  return view.center + (x01 - 0.5) * view.rate;
}
function freqToCanvasX(hz: number): number {
  return 0.5 + (hz - view.center) / view.rate;
}

// Demod passband edges (Hz) relative to the tuned carrier, per mode. Uses
// the bandwidth in use.
function modeBand(mode: string): { lo: number; hi: number } {
  const bwHz = bandwidth;
  switch (mode) {
    case 'wbfm': return { lo: -100_000, hi: 100_000 }; // one FM channel
    case 'nfm': return { lo: -bwHz / 2, hi: bwHz / 2 }; // channel width
    case 'am': return { lo: -bwHz, hi: bwHz };
    case 'usb': return { lo: lowCut, hi: lowCut + bwHz };
    case 'lsb': return { lo: -lowCut - bwHz, hi: -lowCut };
    case 'cw': return { lo: -bwHz / 2, hi: bwHz / 2 }; // heard as a 700 Hz tone
    default: return { lo: -5_000, hi: 5_000 };
  }
}

// Band-plan strip: coloured service segments (40m, 31m, FM, AM, airband, ...)
// mapped onto the currently visible frequency window. Uses canvasXToFreq so it
// scrolls and zooms in lockstep with the waterfall, KiwiSDR-style.
function drawBandPlan(): void {
  const cv = ui.bandPlan;
  const ctx = cv.getContext('2d');
  if (!ctx) return;
  const ratio = window.devicePixelRatio || 1;
  const bw = Math.max(1, Math.floor(cv.clientWidth * ratio));
  const bh = Math.max(1, Math.floor(cv.clientHeight * ratio));
  if (cv.width !== bw || cv.height !== bh) {
    cv.width = bw;
    cv.height = bh;
  }
  const { width: w, height: h } = cv;
  ctx.clearRect(0, 0, w, h);

  const fLo = canvasXToFreq(0);
  const fHi = canvasXToFreq(1);
  const bands = bandsInRange(Math.min(fLo, fHi), Math.max(fLo, fHi));

  ctx.font = `${10 * ratio}px monospace`;
  ctx.textBaseline = 'middle';

  if (bands.length === 0) {
    ctx.fillStyle = '#566';
    ctx.textAlign = 'center';
    ctx.fillText('— no band-plan entries in view —', w / 2, h / 2);
    return;
  }

  for (const band of bands) {
    const x0 = Math.max(0, freqToCanvasX(band.lo) * w);
    const x1 = Math.min(w, freqToCanvasX(band.hi) * w);
    const bw = Math.max(1, x1 - x0);
    const c = BAND_COLORS[band.kind];

    ctx.fillStyle = c.fill;
    ctx.fillRect(x0, 0, bw, h);
    // Edges.
    ctx.fillStyle = c.text;
    ctx.globalAlpha = 0.5;
    ctx.fillRect(x0, 0, 1, h);
    ctx.fillRect(x1 - 1, 0, 1, h);
    ctx.globalAlpha = 1;

    // Label, only if it fits in the segment.
    const tw = ctx.measureText(band.label).width;
    if (bw > tw + 6) {
      ctx.fillStyle = c.text;
      ctx.textAlign = 'center';
      ctx.fillText(band.label, (x0 + x1) / 2, h / 2 + 0.5);
    }
  }
}

function drawFreqStrip(): void {
  const strip = ui.freqStrip;
  const ctx = strip.getContext('2d');
  if (!ctx) return;
  const ratio = window.devicePixelRatio || 1;
  const sw = Math.max(1, Math.floor(strip.clientWidth * ratio));
  const sh = Math.max(1, Math.floor(strip.clientHeight * ratio));
  if (strip.width !== sw || strip.height !== sh) {
    strip.width = sw;
    strip.height = sh;
  }
  ctx.clearRect(0, 0, strip.width, strip.height);

  const { width, height } = strip;
  const freqStart = canvasXToFreq(0);
  const freqEnd = canvasXToFreq(1);
  const span = freqEnd - freqStart;

  // Round frequencies, as many as fit without touching each other.
  const step = niceStep((span * 64 * ratio) / width);
  const decimals = Math.max(0, Math.min(6, 6 - Math.floor(Math.log10(step) + 1e-9)));
  ctx.font = `${11 * ratio}px monospace`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  const minor = step / 5;
  for (let n = Math.ceil(freqStart / minor); n * minor <= freqEnd; n++) {
    const freq = n * minor;
    const x = Math.round(freqToCanvasX(freq) * width);
    const major = n % 5 === 0;
    ctx.fillStyle = major ? '#c5d6e0' : '#4f6878';
    ctx.fillRect(x, 0, Math.max(1, Math.round(ratio)), (major ? 8 : 4) * ratio);
    if (!major) continue;
    const label = (freq / 1e6).toFixed(decimals);
    const half = ctx.measureText(label).width / 2;
    if (x - half < 2 * ratio || x + half > width - 2 * ratio) continue;
    ctx.fillText(label, x, 12 * ratio);
  }

  drawPassband(ctx, width, height, 8 * ratio);
  // The marker that can be dragged: the passband as a tab hanging on the ruler.
  const [lo, hi] = markerEnds().map((x) => x * ratio);
  ctx.strokeStyle = '#ffd65a';
  ctx.lineWidth = 2 * ratio;
  ctx.beginPath();
  ctx.moveTo(lo - 4 * ratio, 10 * ratio);
  ctx.lineTo(lo, ratio);
  ctx.lineTo(hi, ratio);
  ctx.lineTo(hi + 4 * ratio, 10 * ratio);
  ctx.stroke();
  const grip = press?.edge ?? hoveredEdge;
  if (grip) {
    ctx.fillStyle = '#fff';
    ctx.fillRect((grip === 'lo' ? lo : hi) - 2 * ratio, 0, 4 * ratio, height);
  }
}

// Shade what we are listening to and mark its frequency. It may sit anywhere in
// the view: click-to-tune does not recentre the band.
function drawPassband(
  ctx: CanvasRenderingContext2D, width: number, height: number, lineHeight = height,
): void {
  const ratio = window.devicePixelRatio || 1;
  const band = modeBand(selectedMode(ui.modeSegments));
  const xLo = freqToCanvasX(tunedFreq + band.lo) * width;
  const xHi = freqToCanvasX(tunedFreq + band.hi) * width;
  ctx.fillStyle = 'rgba(255, 214, 90, 0.2)';
  ctx.fillRect(xLo, 0, Math.max(2 * ratio, xHi - xLo), height);
  ctx.fillStyle = '#ffd65a';
  ctx.fillRect(Math.round(freqToCanvasX(tunedFreq) * width - ratio / 2), 0, 1.5 * ratio, lineHeight);
}

function draw(): void {
  const floor = Number(ui.floorSlider.value);
  const ceiling = Math.max(floor + 1, Number(ui.ceilingSlider.value));
  const r = ensureRenderer(currentFft);
  r.draw(floor, ceiling, view.center, view.rate);

  drawBandPlan();
  if (!ui.spectrum.hidden) spectrum.draw(floor, ceiling, view.center, view.rate);
  const spectrumCtx = ui.spectrum.hidden ? null : ui.spectrum.getContext('2d');
  if (spectrumCtx) drawPassband(spectrumCtx, ui.spectrum.width, ui.spectrum.height);
  drawFreqStrip();
  labels.update(canvasXToFreq(0), canvasXToFreq(1));
  showTuningControls();

  // Update zoom readout
  if (r.zoom > 1) {
    ui.zoomReadout.textContent = `${r.zoom.toFixed(1)}x zoom`;
    ui.zoomReadout.style.display = '';
  } else {
    ui.zoomReadout.style.display = 'none';
  }

  const now = performance.now();
  if (now - lastFpsAt >= 1000) {
    showPaletteBar();
    ui.frameReadout.textContent = `${frameCount} fps`;
    frameCount = 0;
    lastFpsAt = now;
  }
  frameCount += 1;

  requestAnimationFrame(draw);
}

// Frequency entry: a plain number plus a kHz/MHz selector. The typed text is only
// a draft until Enter or the tune button; leaving the field drops the draft.
let editingFrequency = false;

function frequencyUnit(): FrequencyUnit {
  return ui.frequencyUnit.value === 'kHz' ? 'kHz' : 'MHz';
}

// The big readout: every digit is its own element, so the wheel can turn it.
function showReadout(): void {
  const text = formatFrequency(tunedFreq);
  if (ui.freqReadout.firstElementChild && ui.freqReadout.textContent === text) return;
  const [digits, unit] = text.split(' ');
  const unitHz = unit === 'MHz' ? 1e6 : unit === 'kHz' ? 1e3 : 1;
  let place = unitHz * 10 ** (digits.split('.')[0].length - 1);
  const parts: (Node | string)[] = [];
  for (const char of digits) {
    if (char === '.') {
      parts.push(char);
      continue;
    }
    const digit = document.createElement('span');
    digit.className = 'digit';
    digit.dataset.hz = String(Math.round(place));
    digit.textContent = char;
    parts.push(digit);
    place /= 10;
  }
  ui.freqReadout.replaceChildren(...parts, ` ${unit}`);
}

function showFrequency(): void {
  showReadout();
  if (editingFrequency) return;
  ui.frequencyInput.setCustomValidity('');
  ui.frequencyInput.value = frequencyToText(tunedFreq, frequencyUnit());
}

function commitFrequency(): void {
  const hz = parseFrequency(ui.frequencyInput.value, frequencyUnit());
  if (!(hz >= FREQ_MIN_HZ && hz <= FREQ_MAX_HZ)) {
    const unit = frequencyUnit();
    const lo = frequencyToText(FREQ_MIN_HZ, unit);
    const hi = frequencyToText(FREQ_MAX_HZ, unit);
    ui.frequencyInput.setCustomValidity(`Enter a frequency from ${lo} to ${hi} ${unit}`);
    ui.frequencyInput.reportValidity();
    return;
  }
  safeTune({ freq: snapFreq(hz) });
}

function cancelFrequencyEdit(): void {
  editingFrequency = false;
  showFrequency();
}

function onFrequencyBlur(event: FocusEvent): void {
  // Moving between the number, its unit and the tune button is one edit.
  const next = event.relatedTarget;
  if (next === ui.frequencyInput || next === ui.frequencyUnit || next === ui.tuneButton) return;
  cancelFrequencyEdit();
}

function onFrequencyKey(event: KeyboardEvent): void {
  if (event.key === 'Enter') {
    event.preventDefault();
    commitFrequency();
  } else if (event.key === 'Escape') {
    cancelFrequencyEdit();
  }
}

ui.tuneButton.addEventListener('click', commitFrequency);
ui.frequencyInput.addEventListener('input', () => {
  editingFrequency = true;
  ui.frequencyInput.setCustomValidity('');
});
const frequencyFields: HTMLElement[] = [ui.frequencyInput, ui.frequencyUnit];
for (const element of frequencyFields) {
  element.addEventListener('keydown', onFrequencyKey);
  element.addEventListener('blur', onFrequencyBlur);
}
ui.tuneButton.addEventListener('blur', onFrequencyBlur);

const UNIT_KEY = 'germsdr.frequencyUnit';
try {
  if (localStorage.getItem(UNIT_KEY) === 'kHz') ui.frequencyUnit.value = 'kHz';
} catch {
  // Storage blocked: just start in MHz.
}
ui.frequencyUnit.addEventListener('change', () => {
  // A typed draft keeps its digits ("7100", then kHz); otherwise convert.
  ui.frequencyInput.setCustomValidity('');
  showFrequency();
  try {
    localStorage.setItem(UNIT_KEY, frequencyUnit());
  } catch {
    // Not remembered, nothing else to do.
  }
});
showFrequency();

// Wheel over a digit of the big readout. Turns are collected for a moment so a
// quick spin is one request, not twenty.
let digitTimer: number | undefined;
ui.freqReadout.addEventListener('wheel', (event) => {
  const step = Number((event.target as HTMLElement).dataset.hz);
  if (!step || event.deltaY === 0) return;
  event.preventDefault();
  const next = tunedFreq + (event.deltaY < 0 ? step : -step);
  if (next < FREQ_MIN_HZ || next > FREQ_MAX_HZ) return;
  tuneCount += 1; // a status reply already on its way shows the old frequency
  tunedFreq = next;
  showFrequency();
  window.clearTimeout(digitTimer);
  digitTimer = window.setTimeout(() => void tuneQuickly(), 150);
}, { passive: false });

// Receiver panel: open on a computer, folded to its first rows on a phone.
const PANEL_KEY = 'germsdr.panelOpen';
function openPanel(open: boolean): void {
  ui.rxPanel.classList.toggle('collapsed', !open);
  ui.panelToggle.setAttribute('aria-expanded', String(open));
}
let panelOpen = !window.matchMedia('(max-width: 700px), (max-height: 500px)').matches;
try {
  const saved = localStorage.getItem(PANEL_KEY);
  if (saved !== null) panelOpen = saved === '1';
} catch {
  // Storage blocked: use the default for this screen.
}
openPanel(panelOpen);
ui.panelToggle.addEventListener('click', () => {
  const open = ui.rxPanel.classList.contains('collapsed');
  openPanel(open);
  try {
    localStorage.setItem(PANEL_KEY, open ? '1' : '0');
  } catch {
    // Not remembered, nothing else to do.
  }
});
ui.freqReadout.addEventListener('click', () => {
  openPanel(true);
  ui.frequencyInput.focus();
  ui.frequencyInput.select();
});

// Mouse, pen and one finger, the same on the waterfall, spectrum and ruler:
//  - click or tap: listen to that frequency, the picture stays;
//  - drag: move the picture and its frequencies. Past the edge of the received
//    band the admin's receiver moves along when the button is released;
//  - drag the yellow marker on the ruler: tune; its ends: change the bandwidth.
// Two fingers pinch (WaterfallRenderer).
const FREQ_STEP_WHILE_DRAGGING_MS = 120;
const scopes = [ui.canvas, ui.spectrum, ui.bandPlan, ui.labelStrip, ui.freqStrip];
type Edge = 'lo' | 'hi';
let hoveredEdge: Edge | null = null;
const activePointers = new Set<number>();
let press: { id: number; x: number; y: number; center: number; marker: number | null; edge: Edge | null; label?: StationLabel } | undefined;
let dragging = false;
let dragSendTimer: number | undefined;

function onMarker(event: PointerEvent): boolean {
  if (event.target !== ui.freqStrip) return false;
  const width = ui.freqStrip.clientWidth;
  const band = modeBand(selectedMode(ui.modeSegments));
  const slack = event.pointerType === 'mouse' ? 6 : 18;
  const x = event.offsetX;
  return x > freqToCanvasX(tunedFreq + band.lo) * width - slack
    && x < freqToCanvasX(tunedFreq + band.hi) * width + slack;
}

/** Both ends of the marker on the ruler, in CSS pixels. */
function markerEnds(): [number, number] {
  const width = ui.freqStrip.clientWidth;
  const band = modeBand(selectedMode(ui.modeSegments));
  const lo = freqToCanvasX(tunedFreq + band.lo) * width;
  const hi = freqToCanvasX(tunedFreq + band.hi) * width;
  const missing = Math.max(0, 10 - (hi - lo)) / 2; // still visible when zoomed out
  return [lo - missing, hi + missing];
}

function edgeAt(event: PointerEvent): Edge | null {
  const mode = selectedMode(ui.modeSegments);
  if (event.target !== ui.freqStrip || mode === 'wbfm') return null;
  const [lo, hi] = markerEnds();
  const outside = event.pointerType === 'mouse' ? 8 : 20;
  // Leave the middle of a narrow marker for tuning.
  const inside = Math.min(outside, (hi - lo) / 4);
  const x = event.offsetX;
  let edge: Edge | null = null;
  if (x > lo - outside && x < lo + inside) edge = 'lo';
  else if (x > hi - inside && x < hi + outside) edge = 'hi';
  // Without a low cut the end at the carrier stays where it is.
  if (!lowCutKnown && ((mode === 'usb' && edge === 'lo') || (mode === 'lsb' && edge === 'hi'))) return null;
  return edge;
}

/** Move one end of the passband to ``hz`` from the tuned frequency. */
function dragEdge(edge: Edge, hz: number): void {
  const mode = selectedMode(ui.modeSegments);
  if (!isSsb(mode)) {
    const step = mode === 'cw' ? 10 : 100;
    const half = Math.max(0, edge === 'hi' ? hz : -hz);
    setPassband(Math.round((mode === 'am' ? half : 2 * half) / step) * step, 0);
  } else {
    const distance = Math.round(Math.max(0, mode === 'usb' ? hz : -hz) / 10) * 10;
    const high = lowCut + bandwidth;
    const narrowest = inHz(BW_PRESETS[mode].min);
    if ((edge === 'hi') === (mode === 'usb')) setPassband(distance - lowCut, lowCut);
    else {
      const low = Math.min(distance, high - narrowest);
      setPassband(high - low, low);
    }
  }
  const [lo, hi] = markerEnds();
  ui.wfCursorFreq.textContent = lowCut > 0 ? `${lowCut}–${lowCut + bandwidth} Hz` : bandwidthText(bandwidth);
  const room = ui.canvas.clientWidth;
  ui.wfCursorFreq.style.left = `${Math.min(Math.max(edge === 'lo' ? lo : hi, 78), Math.max(78, room - 78))}px`;
  ui.wfCursorFreq.style.top = '6px';
  ui.wfCursorFreq.hidden = false;
}

function setScopeCursor(cursor: string): void {
  for (const scope of scopes) scope.style.cursor = cursor;
}

function endPress(): void {
  press = undefined;
  dragging = false;
  window.clearTimeout(dragSendTimer);
  dragSendTimer = undefined;
  setScopeCursor('');
}

// Tell the server where the view was moved to.
function commitView(): void {
  holdView(2000);
  waterfallClient?.panToHz(view.center);
  if (Math.abs(clampToBand(view.center) - view.center) > 1e-3 * view.rate) {
    // The receiver moves too, and with it perhaps the station.
    tuneCount += 1;
    lastHardwareCenter = view.center;
    window.setTimeout(() => void refreshStatus(), 250);
  }
}

function onScopePress(event: PointerEvent): void {
  if (event.pointerType === 'mouse' && event.button !== 0) return;
  activePointers.add(event.pointerId);
  if (activePointers.size > 1) {
    // Second finger: a pinch, neither a tap nor a drag.
    if (dragging) waterfallClient?.panToHz(clampToBand(view.center));
    endPress();
    return;
  }
  press = {
    id: event.pointerId,
    x: event.clientX,
    y: event.clientY,
    center: view.center,
    marker: onMarker(event) ? tunedFreq : null,
    edge: edgeAt(event),
    label: labels.labelOf(event.target),
  };
}
for (const scope of scopes) scope.addEventListener('pointerdown', onScopePress);

window.addEventListener('pointermove', (event) => {
  if (!press || event.pointerId !== press.id) return;
  if (!dragging) {
    if (Math.hypot(event.clientX - press.x, event.clientY - press.y) <= 5) return;
    dragging = true;
    setScopeCursor(press.edge ? 'col-resize' : press.marker === null ? 'grabbing' : 'ew-resize');
    hideCursorOverlay();
  }
  const width = Math.max(1, ui.canvas.clientWidth);
  const moved = ((event.clientX - press.x) / width) * view.rate;

  if (press.edge) {
    const rect = ui.canvas.getBoundingClientRect();
    tuneCount += 1;
    dragEdge(press.edge, canvasXToFreq((event.clientX - rect.left) / width) - tunedFreq);
    dragSendTimer ??= window.setTimeout(() => {
      dragSendTimer = undefined;
      void tuneQuickly(passbandChanges());
    }, FREQ_STEP_WHILE_DRAGGING_MS);
    return;
  }

  if (press.marker !== null) {
    const edge = 0.45 * lastHardwareRate;
    const lo = Math.max(canvasXToFreq(0), lastHardwareCenter - edge);
    const hi = Math.min(canvasXToFreq(1), lastHardwareCenter + edge);
    tuneCount += 1; // a status reply already on its way shows the old frequency
    tunedFreq = snapFreq(Math.min(hi, Math.max(lo, press.marker + moved)));
    showFrequency();
    dragSendTimer ??= window.setTimeout(() => {
      dragSendTimer = undefined;
      void tuneQuickly();
    }, FREQ_STEP_WHILE_DRAGGING_MS);
    return;
  }

  // Dragging to the right shows lower frequencies, like pulling a map.
  const center = press.center - moved;
  view.center = canMoveBand
    ? Math.min(FREQ_MAX_HZ, Math.max(FREQ_MIN_HZ, center))
    : clampToBand(center);
  // Inside the band the server follows during the drag, so data keeps coming.
  dragSendTimer ??= window.setTimeout(() => {
    dragSendTimer = undefined;
    if ((renderer?.zoom ?? 1) > 1) waterfallClient?.panToHz(clampToBand(view.center));
  }, FREQ_STEP_WHILE_DRAGGING_MS);
});

window.addEventListener('pointerup', (event) => {
  activePointers.delete(event.pointerId);
  if (!press || event.pointerId !== press.id) return;
  const { marker, edge, label } = press;
  const wasDrag = dragging;
  endPress();
  if (!wasDrag && label) {
    tuneToStation(label);
    return;
  }
  if (edge) {
    hideCursorOverlay();
    if (wasDrag) void tuneQuickly(passbandChanges());
    return; // a click on an end does nothing: it would tune by accident
  }
  if (!wasDrag) {
    const rect = ui.canvas.getBoundingClientRect();
    const x01 = Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width));
    safeTune({ freq: snapFreq(canvasXToFreq(x01)) });
    return;
  }
  if (marker !== null) {
    void tuneQuickly();
    return;
  }
  commitView();
});

window.addEventListener('pointercancel', (event) => {
  activePointers.delete(event.pointerId);
  if (press && event.pointerId === press.id) endPress();
});

ui.spectrum.addEventListener('wheel', (event) => {
  event.preventDefault();
  const r = ensureRenderer(currentFft);
  const anchorX = event.offsetX / Math.max(1, ui.spectrum.clientWidth);
  r.setZoom(r.zoom * (event.deltaY < 0 ? 1.25 : 0.8), anchorX);
}, { passive: false });
ui.freqStrip.addEventListener('pointermove', (event) => {
  if (press || event.pointerType === 'touch') return;
  hoveredEdge = edgeAt(event);
  ui.freqStrip.style.cursor = hoveredEdge ? 'col-resize' : onMarker(event) ? 'ew-resize' : '';
});
ui.freqStrip.addEventListener('pointerleave', () => { hoveredEdge = null; });

// Hover frequency/dB readout: a thin crosshair and tooltip aligned with the
// waterfall, band plan and ruler. Uses the same coordinate mapping as clicks,
// so it stays accurate while zooming and dragging.
function updateCursorOverlay(event: MouseEvent): void {
  const rect = ui.canvas.getBoundingClientRect();
  if (rect.width <= 0) return;
  const x = Math.min(rect.right, Math.max(rect.left, event.clientX));
  const y = Math.min(rect.bottom, Math.max(rect.top, event.clientY));
  const x01 = Math.min(1, Math.max(0, (x - rect.left) / rect.width));
  const freq = canvasXToFreq(x01);
  let label = formatFrequency(freq);
  if (lastBins && lastBins.length > 0) {
    const idx = Math.floor((0.5 + (freq - lastBinsCenter) / lastBinsRate) * lastBins.length);
    if (idx in lastBins) label += ` · ${binToDb(lastBins[idx]).toFixed(0)} dB`;
  }
  ui.wfCursorFreq.textContent = label;

  const viewport = ui.canvas.parentElement;
  const vpRect = viewport ? viewport.getBoundingClientRect() : rect;
  const left = x - vpRect.left;
  ui.wfCrosshair.style.left = `${left}px`;
  ui.wfCrosshair.hidden = false;
  const tipX = Math.min(Math.max(left, 78), Math.max(78, vpRect.width - 78));
  ui.wfCursorFreq.style.left = `${tipX}px`;
  ui.wfCursorFreq.style.top = `${Math.max(4, y - vpRect.top - 36)}px`;
  ui.wfCursorFreq.hidden = false;
}

function hideCursorOverlay(): void {
  ui.wfCrosshair.hidden = true;
  ui.wfCursorFreq.hidden = true;
}

// Mouse/pen hover only (touch has no hover); also updates the grab cursor.
ui.canvas.addEventListener('pointermove', (event) => {
  if (event.pointerType === 'touch') return;
  if (!dragging) updateCursorOverlay(event);
});
ui.canvas.addEventListener('pointerleave', (event) => {
  if (event.pointerType === 'touch') return;
  hideCursorOverlay();
});

ui.modeSegments.addEventListener('click', (event) => {
  const target = event.target as HTMLElement;
  const button = target.closest<HTMLButtonElement>('button[data-mode]');
  if (!button) return;
  const newMode = button.dataset.mode ?? 'wbfm';
  const oldMode = selectedMode(ui.modeSegments);
  if (newMode === oldMode) return;
  const oldPassband = [bandwidth, lowCut] as const;
  useMode(newMode);
  void tune({ mode: newMode, ...passbandChanges() }).catch((error: unknown) => {
    // Show again what the server is really using.
    setMode(ui.modeSegments, oldMode);
    setPassband(...oldPassband);
    showNotice(error instanceof Error ? error.message : 'tune failed');
  });
});

/** Every mode starts with its usual bandwidth. */
function useMode(mode: string): void {
  setMode(ui.modeSegments, mode);
  setPassband(inHz((BW_PRESETS[mode] ?? BW_PRESETS.am).default), 0);
}

function tuneTo(freq: number, mode: string): void {
  useMode(mode);
  safeTune({ freq, mode, ...passbandChanges() });
}
function tuneToStation(label: StationLabel): void {
  tuneTo(label.tune ?? label.freq, label.mode);
}
// Mouse and touch are handled with the drag; this is Enter or Space.
ui.labelStrip.addEventListener('click', (event) => {
  const label = event.detail === 0 ? labels.labelOf(event.target) : undefined;
  if (label) tuneToStation(label);
});

for (const [group, choices] of Object.entries(BAND_CHOICES)) {
  const element = document.createElement('optgroup');
  element.label = group;
  for (const { name, freq, mode } of choices) element.append(new Option(name, `${freq}|${mode}`));
  ui.bandSelect.append(element);
}
ui.bandSelect.addEventListener('change', () => {
  const [freq, mode] = ui.bandSelect.value.split('|');
  ui.bandSelect.value = '';
  ui.bandSelect.blur();
  if (mode) tuneTo(Math.round(Number(freq)), mode);
});

// Step buttons: -large -medium -small +small +medium +large, to suit the mode.
const stepButtons = [...ui.stepRow.querySelectorAll('button')];
function showTuningControls(): void {
  const [small, medium, large] = tuningSteps(selectedMode(ui.modeSegments), tunedFreq);
  [-large, -medium, -small, small, medium, large].forEach((hz, i) => {
    const button = stepButtons[i];
    if (button.dataset.hz === String(hz)) return;
    const size = Math.abs(hz);
    const text = size >= 1e6 ? `${size / 1e6}M` : size >= 1e3 ? `${size / 1e3}k` : String(size);
    button.dataset.hz = String(hz);
    button.textContent = (hz < 0 ? '−' : '+') + text;
    button.title = `${hz < 0 ? 'Down' : 'Up'} ${size >= 1e3 ? `${size / 1e3} kHz` : `${size} Hz`}`;
  });
  const own = labels.ownAt(tunedFreq);
  ui.labelButton.classList.toggle('on', Boolean(own));
  ui.labelButton.title = own ? `Remove the label "${own.name}"` : 'Add a label for this frequency';
}
ui.stepRow.addEventListener('click', (event) => {
  const hz = Number((event.target as HTMLElement).dataset.hz);
  const next = tunedFreq + hz;
  if (!hz || next < FREQ_MIN_HZ || next > FREQ_MAX_HZ) return;
  tuneCount += 1; // a status reply already on its way shows the old frequency
  tunedFreq = next;
  showFrequency();
  void tuneQuickly();
});

ui.labelButton.addEventListener('click', () => {
  const own = labels.ownAt(tunedFreq);
  if (own) {
    labels.remove(own);
    return;
  }
  ui.labelInfo.textContent = `${ui.freqReadout.textContent} · ${selectedMode(ui.modeSegments).toUpperCase()}`;
  ui.labelName.value = '';
  ui.labelDialog.showModal();
});
ui.labelCancel.addEventListener('click', () => ui.labelDialog.close());
ui.labelForm.addEventListener('submit', () => {
  const name = ui.labelName.value.trim();
  if (name && !labels.add(Math.round(tunedFreq), name, selectedMode(ui.modeSegments))) {
    showNotice('This browser does not allow saving; the label lasts until you close the page.');
  }
});

ui.zoomIn.addEventListener('click', () => ensureRenderer(currentFft).setZoom((renderer?.zoom ?? 1) * 2));
ui.zoomOut.addEventListener('click', () => ensureRenderer(currentFft).setZoom((renderer?.zoom ?? 1) / 2));
ui.zoomFull.addEventListener('click', () => ensureRenderer(currentFft).setZoom(1));
ui.zoomStation.addEventListener('click', () => {
  const band = modeBand(selectedMode(ui.modeSegments));
  view.center = tunedFreq; // the zoom keeps the station where it is: the middle
  ensureRenderer(currentFft).setZoom(lastHardwareRate / (6 * (band.hi - band.lo)));
  zoomView(renderer!.zoom); // also when the zoom was already right
});
function turnPage(direction: number): void {
  const center = Math.min(FREQ_MAX_HZ, Math.max(FREQ_MIN_HZ, view.center + direction * 0.8 * view.rate));
  view.center = canMoveBand ? center : clampToBand(center);
  commitView();
}
ui.pageDown.addEventListener('click', () => turnPage(-1));
ui.pageUp.addEventListener('click', () => turnPage(1));

// Small choices that only concern this browser.
function remember(key: string, value: string): void {
  try {
    localStorage.setItem(`germsdr.${key}`, value);
  } catch {
    // Not remembered, nothing else to do.
  }
}
function remembered(key: string): string | null {
  try {
    return localStorage.getItem(`germsdr.${key}`);
  } catch {
    return null;
  }
}

function showSpectrum(on: boolean): void {
  ui.spectrum.hidden = !on;
  ui.spectrumButton.setAttribute('aria-pressed', String(on));
}
showSpectrum(remembered('spectrum') !== '0');
ui.spectrumButton.addEventListener('click', () => {
  showSpectrum(Boolean(ui.spectrum.hidden));
  remember('spectrum', ui.spectrum.hidden ? '0' : '1');
});

decoders = setUpDecoders(tuneTo);
adminPanel = setUpAdminPanel(postJson, () => void refreshStatus());

const tabs = [...document.querySelectorAll<HTMLButtonElement>('[role="tab"]')];
function showTab(id: string): void {
  for (const tab of tabs) {
    const selected = tab.id === id;
    tab.setAttribute('aria-selected', String(selected));
    document.getElementById(tab.getAttribute('aria-controls')!)!.hidden = !selected;
  }
}
const lastTab = remembered('tab');
if (tabs.some((tab) => tab.id === lastTab)) showTab(lastTab!);
for (const tab of tabs) {
  tab.addEventListener('click', () => {
    showTab(tab.id);
    remember('tab', tab.id);
  });
}

function showHelp(open: boolean): void {
  ui.helpPanel.hidden = !open;
  if (!open) remember('helpSeen', '1');
}
// Greets a newcomer on a big screen; on a phone it would cover the picture.
if (!remembered('helpSeen') && window.matchMedia('(min-width: 1000px)').matches) showHelp(true);
ui.helpButton.addEventListener('click', () => showHelp(Boolean(ui.helpPanel.hidden)));
ui.helpClose.addEventListener('click', () => showHelp(false));

function showClock(): void {
  const now = new Date();
  ui.clockUtc.textContent = now.toISOString().slice(11, 16);
  ui.clockLocal.textContent = now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', hour12: false });
}
showClock();
window.setInterval(showClock, 1000);

// The palette as a bar over the whole dB range of the two sliders.
function showPaletteBar(): void {
  const lut = makeColorMap(selectedPalette(ui.paletteSelect));
  const at = (db: number): number => ((db + 140) / 140) * 100;
  const floor = at(Number(ui.floorSlider.value));
  const ceiling = at(Number(ui.ceilingSlider.value));
  const stops = Array.from({ length: 11 }, (_, i) => {
    const c = Math.round(i * 25.5) * 4;
    return `rgb(${lut[c]} ${lut[c + 1]} ${lut[c + 2]}) ${(floor + ((ceiling - floor) * i) / 10).toFixed(1)}%`;
  });
  ui.paletteBar.style.background = `linear-gradient(90deg, ${stops.join(', ')})`;
}

ui.gainSlider.addEventListener('input', updateRangeOutputs);
ui.gainSlider.addEventListener('change', () => safeTune({ gain: gainValue(ui.gainSlider) }));

// Bandwidth boxes: Enter or leaving the box applies, arrows go in steps.
for (const input of [ui.bwInput, ui.lowCutInput]) {
  const isLow = input === ui.lowCutInput;
  const apply = (hz: number): void => {
    if (Number.isFinite(hz) && hz !== (isLow ? lowCut : bandwidth)) {
      // Moving the low cut leaves the upper end where it is.
      const high = lowCut + bandwidth;
      const low = Math.min(hz, high - inHz(BW_PRESETS[selectedMode(ui.modeSegments)].min));
      if (isLow) setPassband(high - low, low);
      else setPassband(hz, lowCut);
      safeTune(passbandChanges());
    }
    input.value = String(isLow ? lowCut : bandwidth / 1000); // the number really used
  };
  const typed = (): number => {
    const number = parseFrequency(input.value, 'kHz');
    return isLow ? number / 1000 : number;
  };
  input.addEventListener('focus', () => input.select());
  input.addEventListener('change', () => apply(typed()));
  input.addEventListener('keydown', (event) => {
    if (event.key === 'Enter') {
      apply(typed());
      input.select();
    } else if (event.key === 'Escape') {
      input.value = String(isLow ? lowCut : bandwidth / 1000);
      input.blur();
    } else if (event.key === 'ArrowUp' || event.key === 'ArrowDown') {
      event.preventDefault();
      const step = isLow ? 50 : inHz(BW_PRESETS[selectedMode(ui.modeSegments)].step);
      apply(Math.max(0, (isLow ? lowCut : bandwidth) + (event.key === 'ArrowUp' ? step : -step)));
    }
  });
}
ui.bwReset.addEventListener('click', () => {
  setPassband(inHz(BW_PRESETS[selectedMode(ui.modeSegments)].default), 0);
  safeTune(passbandChanges());
});

// Squelch slider
ui.squelchSlider.addEventListener('input', () => {
  const v = Number(ui.squelchSlider.value);
  ui.squelchOutput.textContent = v <= -150 ? 'off' : `${v.toFixed(0)} dBFS`;
});
ui.squelchSlider.addEventListener('change', () => safeTune({ squelch: Number(ui.squelchSlider.value) }));

// PPM slider
ui.ppmSlider.addEventListener('input', () => {
  const v = Number(ui.ppmSlider.value);
  ui.ppmOutput.textContent = v === 0 ? '0' : `${v > 0 ? '+' : ''}${v}`;
});
ui.ppmSlider.addEventListener('change', () => safeTune({ ppm: Number(ui.ppmSlider.value) }));

// Hardware options
ui.wideFilterCheck.addEventListener('change', () => safeTune({ wide_filter: ui.wideFilterCheck.checked }));
ui.rtlAgcCheck.addEventListener('change', () => safeTune({ rtl_agc: ui.rtlAgcCheck.checked }));
ui.biasTeeCheck.addEventListener('change', () => safeTune({ bias_tee: ui.biasTeeCheck.checked }));
ui.directSamplingSelect.addEventListener('change', () =>
  safeTune({ direct_sampling: Number(ui.directSamplingSelect.value) }));

// Dragging the zoom slider drives the SAME zoom as the mouse wheel. setZoom
// applies it, sends the view to the backend and (via onZoomChange) updates the
// readout. We update the readout here too for instant feedback while dragging.
ui.zoomSlider.addEventListener('input', () => {
  const zoom = sliderToZoom(Number(ui.zoomSlider.value));
  ui.zoomOutput.textContent = `${zoom.toFixed(1)}x`;
  ensureRenderer(currentFft).setZoom(zoom);
});

ui.volumeSlider.addEventListener('input', updateVolumeOutput);

// A slider moved with the mouse or a finger gives the keyboard back to tuning.
document.querySelectorAll<HTMLInputElement>('input[type="range"]').forEach((slider) => {
  slider.addEventListener('pointerup', () => window.setTimeout(() => slider.blur()));
});
ui.fftSelect.addEventListener('change', () => safeTune({ fft_size: Number(ui.fftSelect.value) }));
ui.paletteSelect.addEventListener('change', () => {
  renderer?.setColorMap(selectedPalette(ui.paletteSelect));
  spectrum.setColorMap(selectedPalette(ui.paletteSelect));
});
ui.floorSlider.addEventListener('input', updateRangeOutputs);
ui.ceilingSlider.addEventListener('input', updateRangeOutputs);

// Smoothly tracked auto floor/ceiling (see applyAutoContrast).
let autoFloor = Number(ui.floorSlider.value);
let autoCeiling = Number(ui.ceilingSlider.value);
function applyAutoContrast(bins: Uint8Array, immediate: boolean): void {
  const target = computeAutoContrast(bins);
  if (immediate) {
    autoFloor = target.floor;
    autoCeiling = target.ceiling;
  } else {
    autoFloor += (target.floor - autoFloor) * 0.18;
    autoCeiling += (target.ceiling - autoCeiling) * 0.18;
  }
  const floor = Math.round(autoFloor);
  const ceiling = Math.max(floor + 6, Math.round(autoCeiling));
  if (Number(ui.floorSlider.value) !== floor) ui.floorSlider.value = String(floor);
  if (Number(ui.ceilingSlider.value) !== ceiling) ui.ceilingSlider.value = String(ceiling);
  ui.floorOutput.textContent = String(floor);
  ui.ceilingOutput.textContent = String(ceiling);
}

ui.autoContrast.addEventListener('change', () => {
  if (ui.autoContrast.checked && lastBins) {
    applyAutoContrast(lastBins, true);
  }
});

let recorder: Recorder | undefined;
const recordButton = document.getElementById('recordButton') as HTMLButtonElement;
const recordTime = document.getElementById('recordTime')!;

function showRecording(): void {
  const label = recorder ? 'Stop and save the recording' : 'Record';
  recordButton.setAttribute('aria-pressed', String(!!recorder));
  recordButton.setAttribute('aria-label', label);
  recordButton.title = label;
  recordTime.hidden = !recorder;
  ui.modeReadout.parentElement!.hidden = !!recorder;
  if (!recorder) return;
  const seconds = Math.floor(recorder.seconds);
  const minutes = String(Math.floor(seconds / 60) % 60).padStart(seconds >= 3_600 ? 2 : 1, '0');
  const text = `REC ${seconds >= 3_600 ? `${Math.floor(seconds / 3_600)}:` : ''}${minutes}:${String(seconds % 60).padStart(2, '0')}`;
  if (recordTime.textContent !== text) recordTime.textContent = text;
}

function stopRecording(): void {
  const finished = recorder;
  recorder = undefined;
  showRecording();
  if (finished && !finished.save()) showNotice('Nothing was received, so there is no recording');
}

recordButton.addEventListener('click', async () => {
  if (recorder) {
    stopRecording();
    return;
  }
  if (!audio) await startAudio();
  if (!audio || recorder) return;
  recorder = new Recorder(`${(tunedFreq / 1e6).toFixed(4)}MHz_${ui.modeReadout.textContent}`);
  showRecording();
});

window.addEventListener('beforeunload', (event) => {
  if (recorder) event.preventDefault(); // the browser asks before it throws it away
});

function heard(pcm: ArrayBuffer): void {
  if (!recorder) return;
  recorder.add(pcm);
  if (recorder.seconds >= LONGEST_SECONDS) {
    stopRecording();
    showNotice('The recording was saved: two hours is the longest');
  } else {
    showRecording();
  }
}

ui.audioButton.addEventListener('click', () => {
  if (audio) {
    if (recorder) stopRecording();
    audio.close();
    audio = undefined;
    gainNode = undefined;
    ui.audioButton.innerHTML = '<span data-lucide="volume-2"></span>Listen';
    refreshIcons();
    return;
  }
  void startAudio();
});

async function startAudio(): Promise<void> {
  if (audioStarting) return;
  audioStarting = true;
  ui.audioButton.disabled = true;
  try {
    const client = await connectAudio(heard);
    await client.ctx.resume();
    audio = client;

    // Insert a gain node between worklet and destination for volume control
    gainNode = audio.ctx.createGain();
    gainNode.gain.value = Number(ui.volumeSlider.value);
    audio.node.disconnect();
    audio.node.connect(gainNode);
    gainNode.connect(audio.ctx.destination);

    ui.audioButton.innerHTML = '<span data-lucide="volume-x"></span>Stop';
    refreshIcons();
  } catch (error) {
    showNotice(error instanceof Error ? error.message : 'audio failed');
  } finally {
    audioStarting = false;
    ui.audioButton.disabled = false;
  }
}

// --------------------------------------------------------------------------
// Keyboard shortcuts
// --------------------------------------------------------------------------
async function copyWaterfall(): Promise<void> {
  const picture = renderer?.snapshot();
  if (!picture) {
    showNotice('There is no waterfall yet');
    return;
  }
  try {
    // The promise goes in as it is: Safari allows no waiting before write().
    await navigator.clipboard.write([new ClipboardItem({ 'image/png': picture })]);
    showNotice('Waterfall copied, paste it anywhere', true);
  } catch {
    // No https, an old browser, or not allowed: a file is better than nothing.
    try {
      const link = document.createElement('a');
      link.href = URL.createObjectURL(await picture);
      link.download = `germsdr_${new Date().toISOString().slice(0, 19).replace('T', '_').replaceAll(':', '-')}_UTC.png`;
      link.click();
      window.setTimeout(() => URL.revokeObjectURL(link.href), 60_000);
      showNotice('This browser does not allow copying, so the picture was downloaded', true);
    } catch {
      showNotice('The picture could not be made');
    }
  }
}

window.addEventListener('keydown', (event) => {
  // Leave browser shortcuts (Ctrl +) and focused controls alone: arrows belong
  // to a focused slider or list, Space to a focused checkbox or button.
  if (event.ctrlKey || event.metaKey || event.altKey || document.querySelector('dialog[open]')) return;
  const focused = document.activeElement;
  if (focused instanceof HTMLInputElement || focused instanceof HTMLSelectElement) return;
  if (event.key === ' ' && focused?.matches('button, summary')) return;

  switch (event.key) {
    case ' ':
      // Space: toggle audio
      event.preventDefault();
      ui.audioButton.click();
      break;
    case 's':
    case 'S':
      event.preventDefault();
      if (!event.repeat) void copyWaterfall();
      break;
    case '+':
    case '=':
      // Zoom in
      event.preventDefault();
      ensureRenderer(currentFft).setZoom((renderer?.zoom ?? 1) * 1.25);
      break;
    case '-':
    case '_':
      // Zoom out
      event.preventDefault();
      ensureRenderer(currentFft).setZoom((renderer?.zoom ?? 1) * 0.8);
      break;
    case 'ArrowUp':
    case 'ArrowRight': {
      // Nudge frequency up by the snap step (or 1 kHz if no snap)
      event.preventDefault();
      const step = nudgeStepHz();
      safeTune({ freq: snapFreq(Math.min(FREQ_MAX_HZ, tunedFreq + step)) });
      break;
    }
    case 'ArrowDown':
    case 'ArrowLeft': {
      // Nudge frequency down by the snap step
      event.preventDefault();
      const step = nudgeStepHz();
      safeTune({ freq: snapFreq(Math.max(FREQ_MIN_HZ, tunedFreq - step)) });
      break;
    }
    case 'Enter':
      // Enter on the freq input is already handled by keydown on the input
      break;
  }
});

updateRangeOutputs();
updateVolumeOutput();
void refreshStatus();
let sinceStatus = 0;
window.setInterval(() => {
  // Three times as often while listening, for a lively signal meter.
  sinceStatus += 1;
  if (!audio && sinceStatus < 3) return;
  sinceStatus = 0;
  void refreshStatus();
}, 500);
requestAnimationFrame(draw);
