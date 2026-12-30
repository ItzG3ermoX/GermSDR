import { CLIENT_ID } from './ws-client';

// Browser names and notes come from other people: only ever added as text.

interface Visitor {
  cid: string; address: string; country: string; browser: string; admin: boolean; seconds: number;
  hz: number | null; mode: string; listening: boolean; decoder: string;
}
interface Ban { address: string; since: number; until: number | null; note: string }
interface Overview { visitors: Visitor[]; bans: Ban[]; address: string; locator: string }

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

export function setUpAdminPanel(
  postJson: (path: string, body: unknown) => Promise<void>, changed: () => void,
): { show: (admin: boolean) => void } {
  const gear = byId<HTMLButtonElement>('gearButton');
  const dialog = byId<HTMLDialogElement>('adminDialog');
  const list = byId('visitorList');
  const bans = byId('banList');
  const message = byId('adminMessage');
  const locator = byId<HTMLInputElement>('locatorInput');
  const address = byId<HTMLInputElement>('banAddress');
  const time = byId<HTMLSelectElement>('banTime');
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
    if (document.activeElement !== locator && !locator.dataset.edited) locator.value = last.locator;
    // Do not swap a button away from under the finger that presses it.
    if (!list.matches(':active')) draw();
  }

  gear.addEventListener('click', () => {
    say('');
    asking = '';
    delete locator.dataset.edited;
    dialog.showModal();
    void refresh();
    timer = window.setInterval(() => void refresh(), REFRESH_MS);
  });
  dialog.addEventListener('close', () => window.clearInterval(timer));
  dialog.addEventListener('click', (event) => { if (event.target === dialog) dialog.close(); });
  byId('adminClose').addEventListener('click', () => dialog.close());
  locator.addEventListener('input', () => { locator.dataset.edited = '1'; });
  byId('placeForm').addEventListener('submit', (event) => {
    event.preventDefault();
    const value = locator.value.trim();
    delete locator.dataset.edited;
    void act('/api/admin/place', { locator: value }, value ? 'Saved. The map now shows distances.' : 'The receiver is no longer on the map.');
  });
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
