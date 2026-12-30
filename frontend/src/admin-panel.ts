import { CLIENT_ID } from './ws-client';

// Browser names and notes come from other people: only ever added as text.

interface Visitor {
  cid: string; address: string; country: string; browser: string; admin: boolean; seconds: number;
  hz: number | null; mode: string; listening: boolean; decoder: string;
}
interface Ban { address: string; since: number; until: number | null; note: string }
interface Reports {
  on: boolean; name: string; antenna: string; waiting: number; sent: number; last: number | null; problem: string;
}
interface Overview { visitors: Visitor[]; bans: Ban[]; address: string; locator: string; reports: Reports }

const REFRESH_MS = 3_000;
const BAN_TIMES: [string, number | null][] = [['1 hour', 1], ['1 day', 24], ['1 week', 168], ['for good', null]];

function byId<T extends HTMLElement>(id: string): T {
  return document.getElementById(id) as T;
}

function make(tag: string, text = '', className = ''): HTMLElement {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  return node;
}

function button(text: string, action: () => void, className = ''): HTMLButtonElement {
  const node = make('button', text, className) as HTMLButtonElement;
  node.type = 'button';
  node.addEventListener('click', action);
  return node;
}

export function duration(seconds: number): string {
  const minutes = Math.floor(seconds / 60);
  if (minutes < 1) return `${Math.max(0, Math.floor(seconds))} s`;
  if (minutes < 60) return `${minutes} min`;
  const hours = Math.floor(minutes / 60);
  return hours < 48 ? `${hours} h ${minutes % 60} min` : `${Math.floor(hours / 24)} days`;
}

interface City { name: string; region: string; country: string; locator: string }

/** A search box with suggestions. Gives the locator square of the chosen city. */
function setUpCitySearch(choose: (square: string) => void): { clear: () => void } {
  const input = byId<HTMLInputElement>('cityInput');
  const list = byId('cityList');
  const countries = new Intl.DisplayNames(['en'], { type: 'region' });
  let found: City[] = [];
  let marked = -1;
  let timer: number | undefined;
  let question = 0;

  function close(): void {
    window.clearTimeout(timer);
    question += 1; // an answer still on its way comes too late
    found = [];
    marked = -1;
    list.hidden = true;
    input.setAttribute('aria-expanded', 'false');
    input.removeAttribute('aria-activedescendant');
  }

  function take(city: City): void {
    input.value = '';
    close();
    choose(city.locator);
  }

  function mark(index: number): void {
    marked = index;
    [...list.children].forEach((row, i) => row.setAttribute('aria-selected', String(i === index)));
    if (index < 0) return;
    input.setAttribute('aria-activedescendant', `city-${index}`);
    list.children[index].scrollIntoView({ block: 'nearest' });
  }

  function show(cities: City[]): void {
    found = cities;
    list.replaceChildren(...cities.map((city, i) => {
      const row = make('li');
      row.id = `city-${i}`;
      row.setAttribute('role', 'option');
      let country = city.country;
      try { country = countries.of(city.country) ?? country; } catch { /* unknown code: show it */ }
      const where = [city.region === city.name ? '' : city.region, country].filter(Boolean).join(', ');
      row.append(make('b', city.name), make('span', where), make('i', city.locator));
      row.addEventListener('pointerdown', (event) => event.preventDefault()); // keeps the box focused
      row.addEventListener('click', () => take(city));
      return row;
    }));
    if (!cities.length) list.append(make('li', 'No city found. Try a larger one nearby.', 'nobody'));
    list.hidden = false;
    input.setAttribute('aria-expanded', 'true');
    mark(cities.length ? 0 : -1);
    list.scrollIntoView({ block: 'nearest' });
  }

  async function search(): Promise<void> {
    const text = input.value.trim();
    question += 1;
    const own = question;
    // Only the large square, even if somebody types an exact locator.
    const square = /^([a-r]{2}\d{2})([a-x]{2})?$/i.exec(text)?.[1].toUpperCase();
    if (square) {
      show([{ name: `Square ${square}`, region: '', country: '', locator: square }]);
      return;
    }
    if (text.length < 2) {
      close();
      return;
    }
    try {
      const response = await fetch('/api/admin/cities', {
        method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ text }),
      });
      if (response.ok && own === question) show((await response.json()) as City[]);
    } catch {
      // Offline for a moment: the next letter asks again.
    }
  }

  input.addEventListener('input', () => {
    window.clearTimeout(timer);
    timer = window.setTimeout(() => void search(), 150);
  });
  input.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && !list.hidden) {
      event.preventDefault(); // closes the list, not the whole menu
      close();
    } else if (event.key === 'Enter') {
      event.preventDefault();
      if (found[marked]) take(found[marked]);
    } else if ((event.key === 'ArrowDown' || event.key === 'ArrowUp') && found.length) {
      event.preventDefault();
      mark((marked + (event.key === 'ArrowDown' ? 1 : -1) + found.length) % found.length);
    }
  });
  input.addEventListener('focus', () => {
    // The server reads its list of cities now, so the first search is quick.
    void fetch('/api/admin/cities', {
      method: 'POST', headers: { 'content-type': 'application/json' }, body: '{"text":""}',
    }).catch(() => undefined);
  });
  input.addEventListener('blur', close);
  return { clear: () => { input.value = ''; close(); } };
}

export function setUpAdminPanel(
  postJson: (path: string, body: unknown) => Promise<void>, changed: () => void,
): { show: (admin: boolean) => void } {
  const gear = byId<HTMLButtonElement>('gearButton');
  const dialog = byId<HTMLDialogElement>('adminDialog');
  const list = byId('visitorList');
  const bans = byId('banList');
  const message = byId('adminMessage');
  const citySearch = setUpCitySearch((square) => void savePlace(square));
  const address = byId<HTMLInputElement>('banAddress');
  const time = byId<HTMLSelectElement>('banTime');
  const reportName = byId<HTMLInputElement>('reportName');
  const reportAntenna = byId<HTMLInputElement>('reportAntenna');
  let reportsShown = false; // the boxes are filled once, then they are the admin's
  let timer: number | undefined;
  let asking = ''; // cid of the visitor whose ban is being chosen
  let last: Overview | undefined;

  for (const [label] of BAN_TIMES) time.append(new Option(label));

  function say(text: string, bad = false): void {
    message.textContent = text;
    message.classList.toggle('bad', bad);
  }

  async function act(path: string, body: unknown, done: string): Promise<void> {
    try {
      await postJson(path, body);
      say(done);
      asking = '';
      changed();
    } catch (error) {
      say(error instanceof Error ? error.message : 'That did not work', true);
    }
    await refresh();
  }

  function visitorCard(visitor: Visitor, all: Visitor[]): HTMLElement {
    const card = make('li');
    const who = make('div', '', 'visitor-who');
    who.append(make('b', visitor.address || 'unknown address'));
    if (visitor.country) who.append(make('span', visitor.country, 'tag'));
    if (visitor.cid === CLIENT_ID) who.append(make('span', 'you', 'tag own'));
    else if (visitor.admin) who.append(make('span', 'admin', 'tag own'));
    const doing = [
      visitor.hz === null ? '' : `${(visitor.hz / 1e6).toFixed(4)} MHz ${visitor.mode.toUpperCase()}`,
      visitor.listening ? 'listening' : 'only watching',
      visitor.decoder,
    ].filter(Boolean).join(' · ');
    const about = make('div', '', 'visitor-about');
    about.append(make('span', `Here for ${duration(visitor.seconds)}`), make('span', doing), make('span', visitor.browser));
    card.append(who, about);
    if (visitor.admin) return card;

    const actions = make('div', '', 'visitor-actions');
    if (asking === visitor.cid) {
      const others = all.filter((v) => v.address === visitor.address && !v.admin).length - 1;
      actions.append(make('span', others > 0 ? `Ban this address (also ends ${others} more)` : 'Ban this address'));
      for (const [label, hours] of BAN_TIMES) {
        actions.append(button(label, () => void act(
          '/api/admin/ban', { address: visitor.address, hours }, `${visitor.address} is banned ${hours ? `for ${label}` : label}`,
        ), 'danger'));
      }
      actions.append(button('Cancel', () => { asking = ''; draw(); }));
    } else {
      actions.append(
        button('Kick', () => void act('/api/admin/kick', { cid: visitor.cid }, `${visitor.address} was disconnected`)),
        button('Ban…', () => { asking = visitor.cid; draw(); }, 'danger'),
      );
    }
    card.append(actions);
    return card;
  }

  function draw(): void {
    if (!last) return;
    const { visitors, bans: banned } = last;
    if (!visitors.some((v) => v.cid === asking)) asking = '';
    byId('visitorCount').textContent = String(visitors.length);
    list.replaceChildren(...visitors.map((visitor) => visitorCard(visitor, visitors)));
    if (!banned.length) {
      bans.replaceChildren(make('li', 'Nobody is banned.', 'nobody'));
      return;
    }
    bans.replaceChildren(...banned.map((ban) => {
      const row = make('li');
      const left = ban.until === null ? 'for good' : `${duration(ban.until - Date.now() / 1000)} left`;
      row.append(make('b', ban.address), make('span', [left, ban.note].filter(Boolean).join(' · ')));
      row.append(button('Unban', () => void act('/api/admin/unban', { address: ban.address }, `${ban.address} may come back`)));
      return row;
    }));
  }

  async function refresh(): Promise<void> {
    if (!dialog.open) return;
    try {
      const response = await fetch('/api/admin/visitors');
      if (!response.ok) throw new Error();
      last = (await response.json()) as Overview;
    } catch {
      say('Cannot load the list right now', true);
      return;
    }
    byId('placeNow').textContent = last.locator ? `Now shown: ${last.locator}` : 'Your receiver is not on the map.';
    byId('placeHide').hidden = !last.locator;
    showReports(last.reports);
    // Do not swap a button away from under the finger that presses it.
    if (!list.matches(':active')) draw();
  }

  function showReports(reports: Reports): void {
    if (!reportsShown) {
      reportsShown = true;
      reportName.value = reports.name;
      reportAntenna.value = reports.antenna;
    }
    reportName.disabled = reports.on;
    reportAntenna.disabled = reports.on;
    byId('reportToggle').textContent = reports.on ? 'Stop reporting' : 'Start reporting';
    const state = byId('reportState');
    state.classList.toggle('bad', !!reports.problem);
    state.replaceChildren();
    if (!reports.on) {
      state.textContent = 'Off';
      return;
    }
    const facts = [
      reports.problem || 'On',
      reports.sent ? `${reports.sent} sent` : '',
      reports.waiting ? `${reports.waiting} waiting, sent about every 5 minutes` : '',
    ].filter(Boolean).join(' · ');
    state.append(facts);
    if (reports.sent) {
      const link = document.createElement('a');
      link.href = `https://pskreporter.info/pskmap.html?callsign=${encodeURIComponent(reports.name)}`;
      link.target = '_blank';
      link.rel = 'noopener';
      link.textContent = 'See them';
      state.append(' · ', link);
    }
  }

  byId('reportForm').addEventListener('submit', (event) => {
    event.preventDefault();
    if (!last) return;
    const on = !last.reports.on;
    void act('/api/admin/reports', { on, name: reportName.value, antenna: reportAntenna.value },
      on ? 'Reporting to PSK Reporter is on' : 'Reporting to PSK Reporter is off')
      .then(() => { if (last && !message.classList.contains('bad')) reportName.value = last.reports.name; });
  });

  gear.addEventListener('click', () => {
    reportsShown = false;
    say('');
    asking = '';
    citySearch.clear();
    dialog.showModal();
    void refresh();
    timer = window.setInterval(() => void refresh(), REFRESH_MS);
  });
  dialog.addEventListener('close', () => window.clearInterval(timer));
  dialog.addEventListener('click', (event) => { if (event.target === dialog) dialog.close(); });
  byId('adminClose').addEventListener('click', () => dialog.close());
  function savePlace(square: string): Promise<void> {
    return act('/api/admin/place', { locator: square }, square ? `Saved: square ${square}` : 'Your receiver is no longer on the map');
  }
  byId('placeHide').addEventListener('click', () => void savePlace(''));
  byId('banForm').addEventListener('submit', (event) => {
    event.preventDefault();
    const value = address.value.trim();
    if (!value) return;
    void act('/api/admin/ban', { address: value, hours: BAN_TIMES[time.selectedIndex][1] }, `${value} is banned`)
      .then(() => { if (!message.classList.contains('bad')) address.value = ''; });
  });

  return {
    show: (admin) => {
      gear.hidden = !admin;
      if (!admin && dialog.open) dialog.close();
    },
  };
}
