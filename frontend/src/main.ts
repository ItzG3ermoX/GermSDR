import './styles.css';
import { WaterfallRenderer } from './waterfall';
import { SpectrumView } from './spectrum';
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
  login_available?: boolean;
  source: string;
  running: boolean;
  ring_depth: number;
  dropped_blocks: number;
  waterfall_clients: number;
  audio_clients: number;
  total_clients?: number;
  shared_tuner?: boolean;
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
// Live tuning context from the most recent waterfall frame, used to map a
// click position on the canvas back to an absolute frequency. This is the
// centre/rate of the on-screen SLICE (which follows the tuned signal when
// zoomed), NOT necessarily the hardware centre.
let lastCenterFreq = DEFAULT_FREQ_HZ;
let lastSampleRate = 2_400_000;
// Shared hardware front-end geometry (from /api/status + /api/tune) used to
// convert a cursor-anchored zoom into an absolute pan fraction.
let lastHardwareCenter = DEFAULT_FREQ_HZ;
let lastHardwareRate = 2_400_000;
let lastBins: Uint8Array | null = null;

// Can we pan the current view? Only when zoomed IN (>1x). At 1x the whole
// captured band fills the screen -- there is no extra texture data to slide
// into view. The old "drag retunes hardware" behaviour at 1x was buggy:
// the local texture shift (renderer.setDragOffset) would push the image
// off-screen (black area), and after release the settling logic would
// compute an offset >1.0 from stale frame-center data, keeping the display
// black. Repeated drags could compound into wild frequency jumps (24 MHz).
function canPanView(): boolean {
  return Boolean(renderer) && lastSampleRate > 0 && (renderer!.zoom > 1);
}

// Auto contrast + tuned-freq state live in view-utils / below.
// The absolute frequency we are actually listening to. With click-to-tune the
// waterfall band does NOT recentre on it -- the demodulator follows it inside
// the captured band -- so the tuned frequency can sit off-centre on screen.
let tunedFreq = DEFAULT_FREQ_HZ;

// Debounced sender for server-side zoom/pan: scrolling fires many events, but we
// only want to notify the backend DSP a few times per second. Uses an accumulating
// object so a zoom scroll in the middle of a debounce that also has a pending pan
// doesn't drop the pan — both are sent together on the next flush.
let viewSendTimer: number | undefined;
interface PendingView { zoom?: number; pan?: number }
let pendingView: PendingView = {};
function sendView(zoom: number, pan?: number, anchorX?: number): void {
  pendingView.zoom = zoom;
  if (pan !== undefined) {
    pendingView.pan = pan;
  } else if (anchorX !== undefined && lastHardwareRate > 0) {
    // Cursor-anchored zoom: keep the frequency under the cursor at the same
    // screen position. pan is the view centre as a fraction of the captured
    // hardware band [hardwareCenter ± rate/2].
    // lastSampleRate is the current frame's slice width (Hz on screen).
    const anchorFreq = viewCenterFreq() + (anchorX - 0.5) * lastSampleRate;
    const anchoredPan =
      0.5 + (anchorFreq - lastHardwareCenter) / lastHardwareRate - (anchorX - 0.5) / zoom;
    pendingView.pan = Math.min(1, Math.max(0, anchoredPan));
    if (renderer) renderer.pan = pendingView.pan;
  }
  if (viewSendTimer) return;  // timer already running, accumulates
  viewSendTimer = window.setTimeout(() => {
    waterfallClient?.setView(pendingView.zoom!, pendingView.pan);
    pendingView = {};
    viewSendTimer = undefined;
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
      renderer.pan = previous.pan;
      renderer.setDragOffset(previous.currentDragOffset);
    }
    renderer.setColorMap(selectedPalette(ui.paletteSelect));
    renderer.onViewChange = sendView;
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
function showNotice(message: string): void {
  ui.notice.textContent = message;
  ui.notice.hidden = false;
  window.clearTimeout(noticeTimer);
  noticeTimer = window.setTimeout(() => {
    ui.notice.hidden = true;
  }, 8000);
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
  squelch?: number;
  ppm?: number;
  rtl_agc?: boolean;
  bias_tee?: boolean;
  direct_sampling?: number;
  wide_filter?: boolean;
}

// The server understood the request and refused it; asking again is pointless.
class RefusedError extends Error {}

function bandwidthHz(): number {
  return Math.round(Number(ui.bwSlider.value) * 1000);
}

// What a restarted server has to be told again. Only the admin may set the
// shared receiver; a listener gets the station back if it is in the band.
function settingsToRestore(status: ApiStatus): TuneChanges {
  const { center_freq: center, sample_rate: rate } = status.config;
  const listening: TuneChanges = {
    mode: selectedMode(ui.modeSegments),
    demod_bw: bandwidthHz(),
    squelch: Number(ui.squelchSlider.value),
  };
  if (status.admin || Math.abs(tunedFreq - center) <= 0.45 * rate) {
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
  tunedFreq = result.tuned_freq;
  showFrequency();
  lastHardwareCenter = result.config.center_freq;
  lastHardwareRate = result.config.sample_rate;

  // Optimistic update for immediate post-tune clicks: after setting a freq
  // that recentered the hardware + view, use the new tuned point as lastCenter
  // so the very next click computes the correct relative freq from the (new)
  // slice without waiting for the next waterfall frame.
  // IMPORTANT: only do this when the hardware recentered. For an in-band click
  // the slice centre hasn't moved — overwriting lastCenterFreq with the offset
  // tuned frequency would misalign the band plan / freq ruler until the next
  // waterfall frame arrives (~40 ms later).
  if (result.recentered) {
    lastCenterFreq = tunedFreq;
  }

  // Do NOT send a pan here. The zoom window stays where the user left it; the
  // backend only moves it (edge-follow) if the tuned point leaves the visible
  // window. Sending pan=0.5 here is exactly what made the view recentre on
  // every click. If the hardware recentred (out-of-band jump) reset zoom view.
  if (result.recentered) {
    renderer && (renderer.pan = 0.5);
    waterfallClient?.setView(zoom, 0.5);
  }

  // Use the server's authoritative config for readouts and the bandwidth
  // slider (the backend clamps demod_bw to the mode preset range).
  const cfg = result.config;
  ui.modeReadout.textContent = cfg.mode.toUpperCase();
  updateBwSliderPresets(cfg.mode);
  ui.bwSlider.value = String(cfg.demod_bw / 1000);
  updateBwReadout();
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

// Bandwidth presets per mode (kHz)
const BW_PRESETS: Record<string, { min: number; max: number; step: number; default: number }> = {
  wbfm: { min: 5, max: 15, step: 1, default: 15 },
  nfm:  { min: 6, max: 25, step: 0.5, default: 12.5 },
  am:   { min: 1, max: 20, step: 0.5, default: 5 },
  usb:  { min: 0.2, max: 8, step: 0.1, default: 3 },
  lsb:  { min: 0.2, max: 8, step: 0.1, default: 3 },
  cw:   { min: 0.05, max: 2, step: 0.05, default: 0.5 },
};

function updateBwSliderPresets(mode: string): void {
  const m = (mode || 'wbfm').toLowerCase();
  const p = BW_PRESETS[m] || BW_PRESETS.am;
  ui.bwSlider.min = String(p.min);
  ui.bwSlider.max = String(p.max);
  ui.bwSlider.step = String(p.step);
  const cur = Number(ui.bwSlider.value);
  if (cur < p.min || cur > p.max) {
    ui.bwSlider.value = String(p.default);
  }
  // Wide FM always takes the whole ~200 kHz channel; the slider cuts the sound.
  ui.bwLabel.textContent = m === 'wbfm' ? 'Audio bandwidth' : 'Bandwidth';
  ui.bwSlider.title = `Demodulation bandwidth in kHz. ${m.toUpperCase()} range: ${p.min}-${p.max} kHz`;
}

function updateBwReadout(): void {
  const bwKhz = Number(ui.bwSlider.value);
  const bwHz = Math.round(bwKhz * 1000);
  ui.bwOutput.textContent = `${bwKhz.toFixed(bwKhz < 1 ? 2 : bwKhz < 10 || bwKhz % 1 ? 1 : 0)} kHz`;
  ui.bwReadout.textContent = bwHz >= 1000 ? `${(bwHz / 1000).toFixed(bwHz % 1000 ? 1 : 0)} kHz` : `${bwHz} Hz`;
}

// Signal strength display helpers
function updateSignalMeter(signalDb: number, squelchOpen: boolean): void {
  // The server measures the channel only while somebody listens to it.
  const measured = signalDb > -159;
  const clamped = Math.max(-120, Math.min(-20, signalDb));
  ui.sigBar.style.width = `${measured ? clamped + 120 : 0}%`;
  ui.sigReadout.textContent = measured ? `${signalDb.toFixed(1)} dBFS` : '–';
  const hue = signalDb > -40 ? 120 : signalDb > -70 ? 60 : 0;
  ui.sigBar.style.background = `hsl(${hue}, 80%, 50%)`;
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

async function refreshStatus(): Promise<void> {
  const tunesBefore = tuneCount;
  let response: Response;
  try {
    response = await fetch(clientApi('/api/status'));
  } catch {
    // Server unreachable / restarting: poll again on the next interval.
    return;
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
  ui.clientReadout.textContent = `${total} client${total === 1 ? '' : 's'}${shared ? ' · shared tuner' : ''}`;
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
  // Bandwidth readout
  const bw = status.config.demod_bw || 0;
  ui.bwReadout.textContent = bw >= 1000 ? `${(bw / 1000).toFixed(bw % 1000 ? 1 : 0)} kHz` : `${bw} Hz`;
  // Sample rate readout
  const sr = status.config.sample_rate || 0;
  ui.srReadout.textContent = sr >= 1_000_000 ? `${(sr / 1_000_000).toFixed(1)} MHz` : sr >= 1_000 ? `${(sr / 1_000).toFixed(0)} kHz` : `${sr} Hz`;
  ui.fftReadout.textContent = `${status.config.fft_size} FFT`;
  ui.fftSelect.value = String(status.config.fft_size);
  setMode(ui.modeSegments, status.config.mode);
  // Don't fight a slider the user is currently dragging.
  if (!isDraggingSlider(ui.gainSlider)) {
    ui.gainSlider.value = status.config.gain === 'auto' ? '-1' : status.config.gain;
    ui.gainOutput.textContent = status.config.gain === '-1' || status.config.gain === 'auto' ? 'auto' : status.config.gain;
  }
  // Bandwidth slider
  if (!isDraggingSlider(ui.bwSlider)) {
    updateBwSliderPresets(status.config.mode);
    if (bw > 0) {
      ui.bwSlider.value = String(bw / 1000);
    }
    updateBwReadout();
  }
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
  ui.rtlAgcCheck.checked = !!status.config.rtl_agc;
  ui.biasTeeCheck.checked = !!status.config.bias_tee;
  ui.directSamplingSelect.value = String(status.config.direct_sampling || 0);
  ui.wideFilterCheck.checked = !!status.config.wide_filter;
  showAdminState(!!status.admin, !!status.login_available);
}

// Shared receiver settings. The server enforces this; disabling them only shows
// a listener what is out of reach.
let isAdmin = false;
function showAdminState(admin: boolean, loginAvailable: boolean): void {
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
    const prevCenter = lastCenterFreq;
    const prevRate = lastSampleRate;
    const prevRows = renderer?.rowsWritten ?? 0;
    const r = ensureRenderer(frame.fftSize);
    // The visible slice changed (zoom changes the slice sample rate; a
    // recentre changes its centre): old history rows were recorded at a
    // different span/dB scale, so wipe them instead of showing stretched
    // ghost bands / hard seams while they scroll out. Skip centre-based
    // clearing while a pan drag is active so the waterfall doesn't blank.
    const rateChanged = prevRate > 0 && Math.abs(frame.sampleRate - prevRate) > 1;
    const centerChanged =
      prevRate > 0 && !dragging && !dragSettling && Math.abs(frame.centerFreq - prevCenter) > 1;
    if (prevRows > 0 && (rateChanged || centerChanged)) {
      r.clearHistory();
      spectrum.reset();
    }
    lastCenterFreq = frame.centerFreq;
    lastSampleRate = frame.sampleRate;
    r.pushRow(frame.bins);
    spectrum.push(frame.bins);
    lastBins = frame.bins;

    // Auto contrast: follow the signal distribution, smoothly (updating the
    // sliders every row made the whole waterfall flicker as noise stats
    // wobbled). Only while the user isn't dragging either slider.
    if (ui.autoContrast.checked && !isDraggingSlider(ui.floorSlider) && !isDraggingSlider(ui.ceilingSlider)) {
      applyAutoContrast(frame.bins, false);
    }

    // Keep the live drag shift in sync as re-centred slices arrive.
    // IMPORTANT: while the user is actively grabbing (dragging), the mouse
    // gesture owns the visual offset (set directly in the mousemove handler for
    // instant response). Calling refresh here would fight the current mouse
    // position and cause the "weird distortion / jumping" while dragging.
    // Only converge the view when not actively dragging (or in post-release settling).
    if (!dragging) {
      refreshDragOffset();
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

// Frequency at the CENTRE of what is currently on screen. Normally this is the
// slice centre from the latest frame, but WHILE dragging the shader slides the
// image by renderer.dragOffset (screen-fraction) before the backend re-centres.
// We mirror that same shift here so the frequency ruler + band plan track the
// dragged image instead of staying pinned to the not-yet-updated slice centre
// (which made the strip look offset during a drag).
function viewCenterFreq(): number {
  const dragShift = (renderer?.currentDragOffset ?? 0) * lastSampleRate;
  return lastCenterFreq - dragShift;
}

// Map a normalised canvas X (0..1, left..right) to an absolute frequency.
// With server-side zoom the latest frame's centerFreq/sampleRate already
// describe exactly the on-screen slice, so the canvas maps linearly across it.
function canvasXToFreq(x01: number): number {
  return viewCenterFreq() + (x01 - 0.5) * lastSampleRate;
}

// Inverse: absolute frequency -> normalised canvas X (may fall outside 0..1).
function freqToCanvasX(hz: number): number {
  return 0.5 + (hz - viewCenterFreq()) / lastSampleRate;
}

// Demod passband edges (Hz) relative to the tuned carrier, per mode. Uses
// the actual bandwidth slider value when available, with sensible defaults.
function modeBand(mode: string): { lo: number; hi: number } {
  const bwHz = Math.round((Number(ui.bwSlider.value) || 0) * 1000);
  switch (mode) {
    case 'wbfm': return { lo: -100_000, hi: 100_000 }; // one FM channel
    case 'nfm': return { lo: -bwHz / 2, hi: bwHz / 2 }; // channel width
    case 'am': return { lo: -bwHz, hi: bwHz };
    case 'usb': return { lo: 0, hi: bwHz || 3_000 };
    case 'lsb': return { lo: -(bwHz || 3_000), hi: 0 };
    case 'cw': {
      // CW is received as USB with the carrier shifted to a ~700 Hz BFO tone;
      // the passband runs from the carrier up past the pitch.
      const cwBw = Math.max(50, Math.min(bwHz || 500, 2000));
      return { lo: 0, hi: 700 + cwBw / 2 };
    }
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
  r.draw(floor, ceiling);

  drawBandPlan();
  spectrum.draw(floor, ceiling, r.currentDragOffset);
  const spectrumCtx = ui.spectrum.getContext('2d');
  if (spectrumCtx) drawPassband(spectrumCtx, ui.spectrum.width, ui.spectrum.height);
  drawFreqStrip();

  // Update zoom readout
  if (r.zoom > 1) {
    ui.zoomReadout.textContent = `${r.zoom.toFixed(1)}x zoom`;
    ui.zoomReadout.style.display = '';
  } else {
    ui.zoomReadout.style.display = 'none';
  }

  const now = performance.now();
  if (now - lastFpsAt >= 1000) {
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
  digitTimer = window.setTimeout(() => safeTune({ freq: tunedFreq }), 150);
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

// Click-to-tune: a click on the waterfall moves the listening point to the
// frequency under the cursor WITHOUT recentring the band -- the waterfall stays
// put and the tuning cursor moves to where you clicked. We track the press
// position only so a sloppy click that drifts a few pixels still tunes, while a
// real drag (>5px) is ignored.
let pressX = 0;
let pressY = 0;
let mousedownOnCanvas = false; // so we can reliably detect a click that started on the waterfall even if the mouseup target is not exactly the canvas element
// Drag-to-pan state. Active only when zoomed in (>1x) -- at 1x the whole band is
// already on screen so there's nothing to pan to. While dragging we slide the
// current texture locally (renderer.setDragOffset) for an instant, lag-free feel
// and stream the new view centre to the backend as an absolute frequency; on
// release the backend delivers a re-centred slice and we clear the local shift.
let dragging = false;
let dragSettling = false;  // true after release until the slice reaches the
                           // committed centre (offset converges to ~0)
let dragPrevOffset = Number.NaN; // last settling offset (stall detection)
let dragStartX = 0;
let dragStartCenter = 0;   // slice centre freq (Hz) at the moment the grab began
let dragStartRate = 0;     // slice width (Hz) at the moment the grab began
let dragDesiredCenter = 0; // where the mouse currently wants the view centred
// maximum safe local drag offset before committing the pan to the backend
const DRAG_COMMIT_THRESHOLD = 0.3;

// After mouseup, smoothly converges the local texture shift to zero as the
// backend delivers re-centred slices. Each incoming frame nudges the offset
// closer to zero because lastCenterFreq approaches dragDesiredCenter; once
// the difference is negligible we pin the shift to exactly 0 and stop.
function refreshDragOffset(): void {
  if (!renderer || lastSampleRate <= 0) return;
  if (!dragging && !dragSettling) return;
  const offset = (lastCenterFreq - dragDesiredCenter) / lastSampleRate;
  if (!dragging) {
    // The backend clamps the view at the captured-band edge while zoomed, so
    // a drag that overshoots the edge can never reach dragDesiredCenter. If
    // the delivered slice stops moving (offset unchanged between frames),
    // accept the clamped slice as final; otherwise the ruler/click mapping
    // would stay shifted and the edge texture would stay dragged off-screen.
    const stalled = Number.isFinite(dragPrevOffset)
      && Math.abs(offset - dragPrevOffset) < 1e-4
      && Math.abs(offset) >= 0.002;
    dragPrevOffset = offset;
    if (Math.abs(offset) < 0.002 || stalled) {
      dragDesiredCenter = lastCenterFreq;
      renderer.setDragOffset(0);
      dragSettling = false;
      dragPrevOffset = Number.NaN;
      return;
    }
  }
  renderer.setDragOffset(offset);
}

// A press ARMS a potential drag; the drag only ACTIVATES once the pointer moves
// past a small threshold (so a click still tunes). This arm-then-activate split
// avoids depending on a zoom read at the instant of pointerdown.
// Pointer events unify mouse, touch and pen: a single tap tunes, a single
// drag pans while zoomed, and multi-touch is left to the pinch-zoom handler.
let dragArmed = false;
const activePointers = new Set<number>();
let primaryPointerId: number | null = null;

function onScopePress(event: PointerEvent): void {
  if (event.pointerType === 'mouse' && event.button !== 0) return;
  activePointers.add(event.pointerId);
  if (activePointers.size > 1) {
    // Second finger: this is a pinch gesture, not a tap/drag. Cancel any
    // in-progress single-pointer gesture and let WaterfallRenderer handle it.
    dragArmed = false;
    mousedownOnCanvas = false;
    primaryPointerId = null;
    if (dragging) {
      dragging = false;
      dragSettling = false;
      dragPrevOffset = Number.NaN;
      renderer?.setDragOffset(0);
      ui.canvas.style.cursor = '';
    }
    return;
  }
  primaryPointerId = event.pointerId;
  mousedownOnCanvas = true;
  pressX = event.clientX;
  pressY = event.clientY;
  dragArmed = true;
  dragStartX = event.clientX;
}
// The spectrum above the waterfall tunes, pans and zooms the same way.
for (const scope of [ui.canvas, ui.spectrum]) scope.addEventListener('pointerdown', onScopePress);
ui.spectrum.addEventListener('wheel', (event) => {
  event.preventDefault();
  const r = ensureRenderer(currentFft);
  const anchorX = event.offsetX / Math.max(1, ui.spectrum.clientWidth);
  r.setZoom(r.zoom * (event.deltaY < 0 ? 1.25 : 0.8), anchorX);
}, { passive: false });

window.addEventListener('pointermove', (event) => {
  if (event.pointerId !== primaryPointerId) return;
  // Activate the drag the first time the pointer moves >4px while armed and
  // zoomed in. (At 1x there's nothing to pan to, so we leave it to tune-click.)
  if (dragArmed && !dragging) {
    const moved = Math.hypot(event.clientX - pressX, event.clientY - pressY);
    if (moved > 4 && canPanView()) {
      dragging = true;
      dragSettling = false;
      dragPrevOffset = Number.NaN;
      dragStartX = pressX;
      dragStartCenter = lastCenterFreq;
      dragStartRate = lastSampleRate;
      dragDesiredCenter = lastCenterFreq;
      ui.canvas.style.cursor = 'grabbing';
    }
  }
  if (!dragging || !renderer) return;

  const rect = ui.canvas.getBoundingClientRect();

  // If the hardware capture rate changed mid-drag, re-anchor everything so the
  // gesture stays 1:1 and can't compute a wildly off-band centre.
  if (lastSampleRate > 0 && lastSampleRate !== dragStartRate) {
    dragStartX = event.clientX;
    dragStartCenter = lastCenterFreq;
    dragStartRate = lastSampleRate;
  }

  const f = (event.clientX - dragStartX) / Math.max(1, rect.width); // screen-fraction
  // Drag RIGHT (f > 0) reveals LOWER frequencies, so the view centre decreases.
  dragDesiredCenter = dragStartCenter - f * dragStartRate;
  // Slide the on-screen texture with the mouse, INSTANTLY. The offset is purely
  // local (measured from the last commit or drag start), so the texture never
  // shifts more than DRAG_COMMIT_THRESHOLD away from the on-screen data, and
  // the black-band-at-the-edge artifact is bounded to ≤ threshold screen-fraction.
  renderer.setDragOffset(f);

  // Mid-drag pan commit: when the local texture shift approaches the edge of the
  // captured slice, commit the current view centre to the backend and reset the
  // local offset. The visual centre stays constant because we update
  // lastCenterFreq + re-anchor the drag baseline at the same time:
  //   before: center = lastCenterFreq - f * rate
  //   after:  center = dragDesiredCenter - 0 * rate = dragDesiredCenter
  // Since dragDesiredCenter = lastCenterFreq - f * rate, they are the same.
  // The very next frame from the server will already be centred at the committed
  // centre, so no jump-back on the next local shift.
  if (dragging && waterfallClient && Math.abs(f) > DRAG_COMMIT_THRESHOLD) {
    waterfallClient.panToHz(dragDesiredCenter);
    lastCenterFreq = dragDesiredCenter;
    dragStartCenter = dragDesiredCenter;
    dragStartX = event.clientX;
    renderer.setDragOffset(0);
  }
});

window.addEventListener('pointerup', (event) => {
  activePointers.delete(event.pointerId);
  if (event.pointerId !== primaryPointerId) return;
  primaryPointerId = null;
  dragArmed = false;
  if (dragging) {
    dragging = false;
    dragSettling = true; // keep converging the local shift after release
    dragPrevOffset = Number.NaN;
    ui.canvas.style.cursor = '';
    // Commit the final centre. The local shift is NOT force-cleared here; it
    // converges to zero as re-centred frames arrive (see frame handler), so
    // there's no jump-back flash.
    waterfallClient?.panToHz(dragDesiredCenter);
    // Do NOT optimistically update lastCenterFreq here — that would make the
    // very next frame compute offset=0 in refreshDragOffset and terminate
    // settling immediately, snapping the texture back before the backend
    // responds. The settling loop handles convergence naturally as re-centred
    // frames arrive, and viewCenterFreq() still returns dragDesiredCenter
    // during settling (since dragOffset * rate = lastCenterFreq - dragDesiredCenter),
    // so click-to-tune after drag works correctly.
    mousedownOnCanvas = false;
    return; // a drag is never a tune click
  }

  const moved = Math.hypot(event.clientX - pressX, event.clientY - pressY);
  if (moved > 5) return; // it was a drag/pan, not a tune click

  // Click-to-tune must have started on the canvas (we use this flag because
  // after a drag or when the cursor is on the edge/border, event.target on
  // window mouseup may not be exactly the canvas).
  const startedOnCanvas = mousedownOnCanvas;
  mousedownOnCanvas = false;
  if (!startedOnCanvas) return;

  const rect = ui.canvas.getBoundingClientRect();
  const x01 = Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width));
  const freq = snapFreq(canvasXToFreq(x01));

  // The latest frame's centerFreq/sampleRate describe exactly the on-screen
  // slice, so canvasXToFreq maps the click linearly across it. tune() sends
  // this to the backend, which moves the listening point there (and only
  // recentres the hardware if it falls outside the captured band).
  safeTune({ freq });
});

window.addEventListener('pointercancel', (event) => {
  activePointers.delete(event.pointerId);
  if (event.pointerId !== primaryPointerId) return;
  primaryPointerId = null;
  dragArmed = false;
  mousedownOnCanvas = false;
  if (dragging) {
    dragging = false;
    dragSettling = false;
    dragPrevOffset = Number.NaN;
    renderer?.setDragOffset(0);
    ui.canvas.style.cursor = '';
  }
});

// Hover frequency/dB readout: a thin crosshair and tooltip aligned with the
// waterfall, band plan and ruler. Uses the same coordinate mapping as clicks,
// so it stays accurate during zoom, drag-settling and local drag shifts.
function updateCursorOverlay(event: MouseEvent): void {
  const rect = ui.canvas.getBoundingClientRect();
  if (rect.width <= 0) return;
  const x = Math.min(rect.right, Math.max(rect.left, event.clientX));
  const y = Math.min(rect.bottom, Math.max(rect.top, event.clientY));
  const x01 = Math.min(1, Math.max(0, (x - rect.left) / rect.width));
  const freq = canvasXToFreq(x01);
  let label = formatFrequency(freq);
  if (lastBins && lastBins.length > 0) {
    const idx = Math.min(lastBins.length - 1, Math.max(0, Math.floor(x01 * lastBins.length)));
    label += ` · ${binToDb(lastBins[idx]).toFixed(0)} dB`;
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
  if (!dragging) {
    ui.canvas.style.cursor = canPanView() ? 'grab' : '';
    updateCursorOverlay(event);
  }
});
ui.canvas.addEventListener('pointerleave', (event) => {
  if (event.pointerType === 'touch') return;
  if (!dragging) ui.canvas.style.cursor = '';
  hideCursorOverlay();
});

ui.modeSegments.addEventListener('click', (event) => {
  const target = event.target as HTMLElement;
  const button = target.closest<HTMLButtonElement>('button[data-mode]');
  if (!button) return;
  const newMode = button.dataset.mode ?? 'wbfm';
  const oldMode = selectedMode(ui.modeSegments);
  if (newMode === oldMode) return;
  const oldBw = Number(ui.bwSlider.value);
  // Apply the new mode's default bandwidth BEFORE tuning. Otherwise tune()
  // would send the previous mode's slider value, which the backend clamps to
  // the new mode's max (e.g. 15 kHz WBFM -> 8 kHz USB) instead of using the
  // mode default, leaving the slider and DSP disagreeing.
  const preset = BW_PRESETS[newMode] ?? BW_PRESETS.am;
  setMode(ui.modeSegments, newMode);
  updateBwSliderPresets(newMode);
  ui.bwSlider.value = String(preset.default);
  updateBwReadout();
  void tune({ mode: newMode, demod_bw: bandwidthHz() }).catch((error: unknown) => {
    // Revert the button highlight and bandwidth slider so the UI doesn't lie
    // about what the server is actually using.
    setMode(ui.modeSegments, oldMode);
    updateBwSliderPresets(oldMode);
    ui.bwSlider.value = String(oldBw);
    updateBwReadout();
    showNotice(error instanceof Error ? error.message : 'tune failed');
  });
});

// Quick band buttons (OpenWebRX-style): set frequency + mode/bandwidth default.
document.querySelectorAll<HTMLButtonElement>('[data-tune-freq]').forEach((button) => {
  button.addEventListener('click', () => {
    const freq = Number(button.dataset.tuneFreq);
    if (!Number.isFinite(freq) || freq <= 0) return;
    const mode = button.dataset.tuneMode;
    if (mode) {
      setMode(ui.modeSegments, mode);
      updateBwSliderPresets(mode);
      const preset = BW_PRESETS[mode] ?? BW_PRESETS.am;
      ui.bwSlider.value = String(preset.default);
      updateBwReadout();
    }
    safeTune(mode ? { freq: snapFreq(freq), mode, demod_bw: bandwidthHz() } : { freq: snapFreq(freq) });
  });
});

ui.gainSlider.addEventListener('input', updateRangeOutputs);
ui.gainSlider.addEventListener('change', () => safeTune({ gain: gainValue(ui.gainSlider) }));

// Bandwidth slider
ui.bwSlider.addEventListener('input', updateBwReadout);
ui.bwSlider.addEventListener('change', () => safeTune({ demod_bw: bandwidthHz() }));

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

ui.audioButton.addEventListener('click', async () => {
  if (audio) {
    audio.close();
    audio = undefined;
    gainNode = undefined;
    ui.audioButton.innerHTML = '<span data-lucide="volume-2"></span>Listen';
    refreshIcons();
    return;
  }

  if (audioStarting) return;
  audioStarting = true;
  ui.audioButton.disabled = true;
  try {
    const client = await connectAudio();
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
});

// --------------------------------------------------------------------------
// Keyboard shortcuts
// --------------------------------------------------------------------------
window.addEventListener('keydown', (event) => {
  // Leave browser shortcuts (Ctrl +) and focused controls alone: arrows belong
  // to a focused slider or list, Space to a focused checkbox or button.
  if (event.ctrlKey || event.metaKey || event.altKey || ui.loginDialog.open) return;
  const focused = document.activeElement;
  if (focused instanceof HTMLInputElement || focused instanceof HTMLSelectElement) return;
  if (event.key === ' ' && focused?.matches('button, summary')) return;

  switch (event.key) {
    case ' ':
      // Space: toggle audio
      event.preventDefault();
      ui.audioButton.click();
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
window.setInterval(() => void refreshStatus(), 1500);
requestAnimationFrame(draw);
