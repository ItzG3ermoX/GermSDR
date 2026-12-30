import { distanceKm, kmText, locatorCentre } from './geo';
import type { Point } from './geo';
import { CLIENT_ID, endedByAdmin } from './ws-client';
import type { Place, PlaceMap } from './place-map';

// Decoded text comes from the air: anybody can send anything. It is only ever
// put on the page as text, never as HTML.

interface Preset { label: string; hz: number; mode: string }
interface DecoderInfo {
  key: string; label: string; group: string; help: string; available: boolean; allowed: boolean;
  install?: string;
  map?: boolean;
  view: 'voice' | 'text' | 'log' | 'rds' | 'table' | 'image';
  presets: Preset[];
}
type Row = Record<string, string | number>;

const MAX_LOG = 400;
const MAX_TEXT = 20_000;
// Rows disappear when nothing was heard for this many seconds.
const ROW_LIFE: Record<string, number> = { adsb: 120, ais: 900 };
// The same for places on the map. Radio amateurs do not move, but fall silent.
const PLACE_LIFE = 3_600;
const COLUMNS: Record<string, [string, string, string?][]> = {
  adsb: [['flight', 'Flight'], ['id', 'Address'], ['altitude', 'Height', 'ft'], ['speed', 'Speed', 'kt'],
    ['course', 'Course', '°'], ['climb', 'Climb', 'ft/min'], ['place', 'Position']],
  ais: [['name', 'Ship'], ['id', 'MMSI'], ['kind', 'Type'], ['speed', 'Speed', 'kn'], ['course', 'Course', '°'],
    ['destination', 'Going to'], ['place', 'Position']],
};

function byId<T extends HTMLElement>(id: string): T {
  return document.getElementById(id) as T;
}

function element(tag: string, className = '', text = ''): HTMLElement {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  return node;
}

function clock(seconds: number): string {
  return new Date(seconds * 1000).toISOString().slice(11, 19);
}

function bytes(data: string): Uint8Array {
  return Uint8Array.from(atob(data), (letter) => letter.charCodeAt(0));
}

export function setUpDecoders(tuneTo: (hz: number, mode: string) => void): { refresh: () => void; setHome: (locator: string) => void } {
  const tab = byId<HTMLButtonElement>('tab-dec');
  const select = byId<HTMLSelectElement>('decoderSelect');
  const presets = byId('decoderPresets');
  const help = byId('decoderHelp');
  const toggle = byId<HTMLButtonElement>('decoderToggle');
  const panel = byId('decoderPanel');
  const title = byId('decoderTitle');
  const state = byId('decoderState');
  const output = byId('decoderOutput');
  const viewButton = byId<HTMLButtonElement>('decoderView');
  const mapBox = byId('decoderMap');
  const mapButton = byId<HTMLButtonElement>('mapButton');
  const closeButton = byId<HTMLButtonElement>('decoderClose');

  let decoders: DecoderInfo[] = [];
  let running: DecoderInfo | null = null;
  let socket: WebSocket | undefined;
  let retry: number | undefined;
  let rows = new Map<string, Row>();
  let table: HTMLTableSectionElement | null = null;
  let canvas: HTMLCanvasElement | null = null;
  let picture = { id: 0, colours: 3, growing: false };
  let places = new Map<string, Place>();
  let map: PlaceMap | null = null;
  let mapWanted = false;
  let mapAlone = false; // opened from the top bar, without a decoder that fills it
  let lastPlaces: Place[] = []; // stay on the map after the decoder has stopped
  let said = { text: '', kind: '' };
  let home: Point | null = null;
  let homeLocator = '';
  let following = true; // scroll along with the row that is being drawn
  let rds: Record<string, string | number[] | boolean> = {};

  const chosen = (): DecoderInfo | undefined => decoders.find((d) => d.key === select.value);

  function showState(text: string, kind = ''): void {
    said = { text, kind };
    showHead();
  }

  function showHead(): void {
    title.textContent = mapAlone ? 'Map of stations' : running?.label ?? '';
    state.textContent = !mapAlone ? said.text
      : lastPlaces.length ? 'From the last decoder' : 'Start FT8, ADS-B or AIS';
    state.dataset.kind = mapAlone ? '' : said.kind;
    const label = mapAlone ? 'Close' : 'Stop and close';
    closeButton.title = label;
    closeButton.setAttribute('aria-label', label);
  }

  function showChoice(): void {
    const info = chosen();
    presets.replaceChildren();
    if (!info) return;
    const usable = info.available && info.allowed;
    help.textContent = !info.available ? info.install || 'Not installed on this server.'
      : !info.allowed ? 'Pager messages are private. Log in as admin to read them.' : info.help;
    for (const preset of usable ? info.presets : []) {
      const button = element('button', '', preset.label) as HTMLButtonElement;
      button.type = 'button';
      button.title = `Tune to ${preset.hz / 1e6} MHz ${preset.mode.toUpperCase()}`;
      button.addEventListener('click', () => {
        tuneTo(preset.hz, preset.mode);
        if (running !== info) start(info);
      });
      presets.append(button);
    }
    const active = running?.key === info.key;
    toggle.disabled = !usable && !active;
    toggle.textContent = active ? 'Stop decoder' : 'Start decoder';
  }

  function fillList(): void {
    const before = select.value;
    select.replaceChildren();
    const groups = new Map<string, HTMLOptGroupElement>();
    for (const info of decoders) {
      let group = groups.get(info.group);
      if (!group) {
        group = document.createElement('optgroup');
        group.label = info.group;
        groups.set(info.group, group);
        select.append(group);
      }
      const note = !info.available ? ' (not installed)' : !info.allowed ? ' (admin)' : '';
      group.append(new Option(info.label + note, info.key));
    }
    if (decoders.some((d) => d.key === before)) select.value = before;
    showChoice();
  }

  async function refresh(): Promise<void> {
    try {
      const response = await fetch('/api/decoders');
      decoders = response.ok ? ((await response.json()) as DecoderInfo[]) : [];
    } catch {
      return; // keep the list; the next refresh brings a new one
    }
    if (!Array.isArray(decoders)) decoders = [];
    tab.hidden = decoders.length === 0;
    mapButton.hidden = !decoders.some((d) => d.map && d.available);
    fillList();
  }

  // --- output --------------------------------------------------------------

  function clear(): void {
    output.replaceChildren();
    output.className = `dec-output ${running?.view ?? ''}`;
    rows = new Map();
    places = new Map();
    lastPlaces = [];
    map?.clear();
    table = null;
    canvas = null;
    rds = {};
    if (running?.view === 'table') {
      const whole = document.createElement('table');
      const head = whole.createTHead().insertRow();
      for (const [, label] of COLUMNS[running.key]) head.append(element('th', '', label));
      table = whole.createTBody();
      output.append(whole);
    }
  }

  function keepAtEnd(change: () => void): void {
    const atEnd = output.scrollHeight - output.scrollTop - output.clientHeight < 40;
    change();
    if (atEnd) output.scrollTop = output.scrollHeight;
  }

  // --- map -------------------------------------------------------------------

  function showMap(): void {
    if (mapAlone) map?.show(lastPlaces);
    if (mapAlone || !running?.map) return;
    const now = Date.now() / 1000;
    for (const [id, place] of places) if (now - place.seen > PLACE_LIFE) places.delete(id);
    const found = running.view === 'table'
      ? [...rows.values()].filter((row) => row.lat !== undefined && row.lon !== undefined).map((row): Place => ({
        id: String(row.flight ?? row.name ?? row.id),
        lat: Number(row.lat),
        lon: Number(row.lon),
        course: row.course === undefined ? undefined : Number(row.course),
        seen: Number(row.seen),
        detail: COLUMNS[running!.key].filter(([name]) => !['flight', 'name', 'place'].includes(name) && row[name] !== undefined)
          .map(([name, label, unit]) => `${label} ${row[name]}${unit === '°' ? '°' : unit ? ` ${unit}` : ''}`).join(', '),
      }))
      : [...places.values()];
    lastPlaces = found;
    viewButton.textContent = mapWanted ? 'List' : found.length ? `Map (${found.length})` : 'Map';
    if (mapWanted) map?.show(found);
    if (home && found.length && running.view === 'log' && said.kind === 'running') {
      const from = home;
      const far = found.reduce((a, b) => (distanceKm(from, b) > distanceKm(from, a) ? b : a));
      showState(`Farthest: ${far.id}, ${kmText(distanceKm(from, far))}`, 'running');
    }
  }

  async function chooseView(): Promise<void> {
    const visible = mapAlone || (mapWanted && !!running?.map);
    viewButton.hidden = mapAlone || !running?.map;
    mapButton.setAttribute('aria-pressed', String(visible));
    viewButton.setAttribute('aria-pressed', String(visible));
    output.hidden = visible;
    mapBox.hidden = !visible;
    panel.classList.toggle('with-map', visible);
    if (visible && !map) {
      try {
        // Loaded only now: most visitors never open it.
        const { PlaceMap: Loaded } = await import('./place-map');
        map ??= new Loaded(mapBox);
        map.setHome(home);
      } catch {
        mapWanted = false;
        if (mapAlone && !running) panel.hidden = true;
        mapAlone = false;
        showState('The map could not be loaded', 'failed');
        return chooseView();
      }
    }
    showHead();
    if (!visible) output.scrollTop = running?.view === 'table' ? 0 : output.scrollHeight;
    showMap();
  }

  function addMessage(event: { place?: Place; time: number; text: string; mhz?: number; audio_hz?: number; snr?: number; slot?: number }): void {
    if (event.place) {
      places.delete(event.place.id);
      places.set(event.place.id, { ...event.place, seen: event.slot ?? event.time });
      later();
    }
    keepAtEnd(() => {
      const line = element('div', 'dec-line');
      line.append(element('time', '', clock(event.slot ?? event.time)));
      const where = event.mhz ? `${event.mhz.toFixed(3)}` : event.audio_hz ? `${event.audio_hz} Hz` : '';
      if (where) line.append(element('i', '', where));
      if (event.snr !== undefined && event.slot) line.append(element('i', '', `${event.snr} dB`.replace('-', '−')));
      line.append(element('span', '', event.text));
      if (home && event.place) line.append(element('em', '', kmText(distanceKm(home, event.place))));
      output.append(line);
      while (output.childElementCount > MAX_LOG) output.firstElementChild!.remove();
    });
  }

  function addText(text: string): void {
    keepAtEnd(() => {
      output.textContent = ((output.textContent ?? '') + text).slice(-MAX_TEXT);
    });
  }

  function showRds(): void {
    output.replaceChildren();
    output.append(element('div', 'rds-name', String(rds.name ?? '…')));
    output.append(element('div', 'rds-text', String(rds.text ?? '')));
    const facts: [string, string][] = [];
    if (rds.programme) facts.push(['Programme', String(rds.programme)]);
    if (rds.pi) facts.push(['Station code', String(rds.pi)]);
    if (rds.clock) facts.push(['Station clock', String(rds.clock)]);
    if (rds.traffic) facts.push(['Traffic news', 'yes']);
    const list = element('dl');
    for (const [name, value] of facts) list.append(element('dt', '', name), element('dd', '', value));
    output.append(list);
    const also = Array.isArray(rds.also) ? rds.also : [];
    if (also.length) {
      const others = element('div', 'dec-presets');
      others.append(element('span', '', 'Also on'));
      for (const mhz of also.slice(0, 24)) {
        const button = element('button', '', mhz.toFixed(1)) as HTMLButtonElement;
        button.type = 'button';
        button.addEventListener('click', () => tuneTo(Math.round(mhz * 1e6), 'wbfm'));
        others.append(button);
      }
      output.append(others);
    }
  }

  function showRows(): void {
    if (!table || !running) return;
    const oldest = Date.now() / 1000 - (ROW_LIFE[running.key] ?? 600);
    for (const [id, row] of rows) if (Number(row.seen) < oldest) rows.delete(id);
    const lines = [...rows.values()]
      .sort((a, b) => String(a.flight ?? a.name ?? '~').localeCompare(String(b.flight ?? b.name ?? '~')))
      .map((row) => {
        const line = document.createElement('tr');
        for (const [name, , unit] of COLUMNS[running!.key]) {
          const cell = document.createElement('td');
          if (name === 'place') {
            const lat = Number(row.lat);
            const lon = Number(row.lon);
            if (row.lat !== undefined && Number.isFinite(lat) && Number.isFinite(lon)) {
              const link = document.createElement('a');
              link.href = `https://www.openstreetmap.org/?mlat=${lat}&mlon=${lon}#map=10/${lat}/${lon}`;
              link.target = '_blank';
              link.rel = 'noreferrer';
              link.textContent = `${lat.toFixed(3)}, ${lon.toFixed(3)}`;
              cell.append(link);
            }
          } else if (row[name] !== undefined) {
            cell.textContent = `${row[name]}${unit ? `${unit === '°' ? '' : ' '}${unit}` : ''}`;
          }
          line.append(cell);
        }
        return line;
      });
    table.replaceChildren(...lines);
    if (said.kind === 'running') showState(`${rows.size} heard`, 'running');
  }

  function startPicture(event: { id: number; name: string; width: number; height: number; colours: number }): void {
    canvas = document.createElement('canvas');
    canvas.width = event.width;
    canvas.height = event.height || 200;
    picture = { id: event.id, colours: event.colours, growing: event.height === 0 };
    const figure = element('figure');
    const caption = element('figcaption', '', `${event.name}, ${clock(event.id / 1000)} UTC`);
    const save = element('button', '', 'Save') as HTMLButtonElement;
    const own = canvas;
    save.type = 'button';
    save.addEventListener('click', () => {
      const link = document.createElement('a');
      link.href = own.toDataURL('image/png');
      link.download = `germsdr-${event.id}.png`;
      link.click();
    });
    caption.append(save);
    figure.append(caption, canvas);
    output.append(figure);
    while (output.childElementCount > 8) output.firstElementChild!.remove();
    figure.scrollIntoView({ block: 'nearest' });
    following = true;
  }

  function addRows(event: { id: number; first: number; count: number; data: string }): void {
    if (!canvas || event.id !== picture.id) return;
    const context = canvas.getContext('2d')!;
    {
      if (picture.growing && event.first + event.count > canvas!.height) {
        const old = context.getImageData(0, 0, canvas!.width, canvas!.height);
        canvas!.height = event.first + event.count + 200;
        context.putImageData(old, 0, 0);
      }
      const source = bytes(event.data);
      const image = context.createImageData(canvas!.width, event.count);
      const step = picture.colours;
      for (let i = 0, n = canvas!.width * event.count; i < n; i += 1) {
        for (let c = 0; c < 3; c += 1) image.data[4 * i + c] = source[i * step + (step === 3 ? c : 0)];
        image.data[4 * i + 3] = 255;
      }
      context.putImageData(image, 0, event.first);
    }
    if (following) {
      const place = canvas.getBoundingClientRect();
      const row = place.top + ((event.first + event.count) * place.height) / canvas.height;
      const low = row + 12 - output.getBoundingClientRect().bottom;
      if (low > 0) output.scrollTop += low;
    }
  }

  // Many arrive at once: draw them together.
  let waiting = false;
  function later(): void {
    if (waiting) return;
    waiting = true;
    window.setTimeout(() => { waiting = false; showRows(); showMap(); }, 250);
  }

  function onEvent(event: any): void {
    switch (event.type) {
      case 'status':
        showState(event.text, event.state);
        if (event.state === 'refused' && running) stop(false);
        break;
      case 'retuned': clear(); break;
      case 'message': addMessage(event); break;
      case 'text': addText(event.text); break;
      case 'image': startPicture(event); break;
      case 'rows': addRows(event); break;
      case 'rds':
        // A new station code means another station: forget the old name.
        if (event.pi && rds.pi && event.pi !== rds.pi) rds = {};
        Object.assign(rds, event);
        showRds();
        break;
      case 'row':
        rows.set(String(event.row.id), event.row);
        later();
        break;
    }
  }

  // --- connection ----------------------------------------------------------

  function connect(): void {
    if (!running) return;
    const protocol = location.protocol === 'https:' ? 'wss' : 'ws';
    const own = new WebSocket(
      `${protocol}://${location.host}/ws/decoder?cid=${encodeURIComponent(CLIENT_ID)}&kind=${running.key}`,
    );
    socket = own;
    own.onopen = () => { if (socket === own) clear(); };
    own.onmessage = (message) => { if (socket === own) onEvent(JSON.parse(message.data as string)); };
    own.onclose = (event) => {
      if (socket !== own || !running || endedByAdmin(event)) return;
      showState('Connection lost, trying again', 'failed');
      retry = window.setTimeout(connect, 2_000);
    };
  }

  function disconnect(): void {
    window.clearTimeout(retry);
    const old = socket;
    socket = undefined;
    old?.close();
  }

  function openPanel(): void {
    panel.hidden = false;
    // On a phone the open controls would cover the result.
    const controls = byId('panelToggle');
    if (window.matchMedia('(max-width: 700px)').matches && controls.getAttribute('aria-expanded') === 'true') controls.click();
  }

  /** The button in the top bar: the map, or back to what was there before. */
  function toggleMap(): void {
    if (mapAlone) {
      mapAlone = false;
      mapWanted = false;
      if (!running) panel.hidden = true;
    } else if (running?.map) {
      mapWanted = !mapWanted;
    } else {
      mapAlone = true;
      openPanel();
    }
    void chooseView();
  }

  function start(info: DecoderInfo): void {
    disconnect();
    // Whoever looks at the map wants the new stations on it.
    if (mapAlone) mapWanted = true;
    mapAlone = false;
    running = info;
    openPanel();
    clear();
    showState('Starting');
    void chooseView();
    connect();
    showChoice();
  }

  function stop(hide = true): void {
    disconnect();
    running = null;
    if (hide && !mapAlone) {
      panel.hidden = true;
      mapButton.setAttribute('aria-pressed', 'false');
    }
    showChoice();
  }

  select.addEventListener('change', () => {
    showChoice();
    const info = chosen();
    if (running && info?.available && info.allowed) start(info); // go straight to the other one
  });
  toggle.addEventListener('click', () => {
    const info = chosen();
    if (running && running.key === info?.key) stop();
    else if (info) start(info);
  });
  output.addEventListener('wheel', () => { following = false; }, { passive: true });
  output.addEventListener('touchmove', () => { following = false; }, { passive: true });
  closeButton.addEventListener('click', () => (mapAlone ? toggleMap() : stop()));
  mapButton.addEventListener('click', toggleMap);
  byId('decoderClear').addEventListener('click', () => clear());
  viewButton.addEventListener('click', () => { mapWanted = !mapWanted; void chooseView(); });
  window.setInterval(() => { showRows(); showMap(); }, 5_000);
  const expand = byId<HTMLButtonElement>('decoderExpand');
  expand.addEventListener('click', () => {
    expand.setAttribute('aria-pressed', String(panel.classList.toggle('large')));
  });
  void refresh();
  return {
    refresh: () => void refresh(),
    setHome: (locator) => {
      if (locator === homeLocator) return;
      homeLocator = locator;
      home = locatorCentre(locator);
      map?.setHome(home);
    },
  };
}
