import * as L from 'leaflet';
import 'leaflet/dist/leaflet.css';
import { bearing, distanceKm, kmText, shortestWay } from './geo';
import type { Point } from './geo';

// Names and notes come from the air: they are only ever added as text.

export interface Place { id: string; lat: number; lon: number; detail?: string; course?: number; seen: number }
interface Shown { marker: L.Marker; place: Place; heading: number | undefined }

const LETTER = 6.8; // width in the names' font, px

function icon(course: number | undefined): L.DivIcon {
  const turn = course === undefined ? undefined : Math.round(Number(course)) % 360;
  const known = turn !== undefined && Number.isFinite(turn);
  const drawn = document.createElement('i');
  drawn.className = known ? 'map-arrow' : 'map-dot';
  if (known) drawn.style.transform = `rotate(${turn}deg)`;
  return L.divIcon({ html: drawn, className: '', iconSize: [16, 16] });
}

const FADE_SECONDS = 3_600;

function details(place: Place, home: Point | null): HTMLElement {
  const box = document.createElement('div');
  const name = document.createElement('b');
  name.textContent = place.id;
  box.append(name);
  const way = home && `${kmText(distanceKm(home, place))}, direction ${Math.round(bearing(home, place))}°`;
  for (const text of [place.detail, way, `heard ${new Date(place.seen * 1000).toISOString().slice(11, 19)} UTC`]) {
    if (!text) continue;
    const line = document.createElement('div');
    line.textContent = text;
    box.append(line);
  }
  return box;
}

export class PlaceMap {
  private readonly map: L.Map;
  private readonly shown = new Map<string, Shown>();
  private home: Point | null = null;
  private homeMarker: L.Marker | null = null;
  private way: L.Polyline | null = null;
  private follow = true; // until the user looks somewhere on their own

  constructor(private readonly root: HTMLElement) {
    this.map = L.map(root, { worldCopyJump: true, minZoom: 1 }).setView([35, 5], 2);
    // Terms: https://operations.osmfoundation.org/policies/tiles/
    L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
      maxZoom: 19,
      referrerPolicy: 'strict-origin-when-cross-origin',
      attribution: '© <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener">OpenStreetMap</a> contributors',
    }).addTo(this.map);
    for (const kind of ['pointerdown', 'wheel', 'keydown']) {
      root.addEventListener(kind, () => { this.follow = false; }, { capture: true, passive: true });
    }
    this.map.on('zoomend', () => this.tidyNames());
    this.map.on('popupopen', (event) => {
      const at = event.popup.getLatLng();
      if (!this.home || !at) return;
      this.way = L.polyline(shortestWay({ lat: at.lat, lon: at.lng }, this.home), {
        color: '#2dd9c0', weight: 2, opacity: 0.85, dashArray: '5 5', interactive: false,
      }).addTo(this.map);
    });
    this.map.on('popupclose', () => {
      this.way?.remove();
      this.way = null;
    });
    new ResizeObserver(() => {
      if (!root.clientWidth) return;
      this.map.invalidateSize();
      this.fit();
    }).observe(root);
  }

  /** Where the receiver is; distances are measured from there. */
  setHome(home: Point | null): void {
    this.map.closePopup();
    this.home = home;
    this.homeMarker?.remove();
    this.homeMarker = null;
    if (!home) return;
    const drawn = document.createElement('i');
    drawn.className = 'map-home';
    this.homeMarker = L.marker([home.lat, home.lon], {
      icon: L.divIcon({ html: drawn, className: '', iconSize: [18, 18] }), title: 'This receiver', alt: 'This receiver', zIndexOffset: 1000,
    }).addTo(this.map);
    this.fit();
  }

  clear(): void {
    this.follow = true;
    this.map.closePopup();
    this.show([]);
  }

  show(places: Iterable<Place>): void {
    const gone = new Set(this.shown.keys());
    let added = false;
    for (const place of places) {
      gone.delete(place.id);
      const old = this.shown.get(place.id);
      const heading = place.course;
      if (!old) {
        const marker = L.marker([place.lat, place.lon], { icon: icon(heading), title: place.id, alt: place.id });
        marker.bindTooltip(() => document.createTextNode(place.id) as unknown as HTMLElement, {
          permanent: true, direction: 'right', offset: [7, 0], className: 'map-name',
        });
        marker.bindPopup(() => details(this.shown.get(place.id)?.place ?? place, this.home));
        marker.addTo(this.map);
        this.shown.set(place.id, { marker, place, heading });
        added = true;
        continue;
      }
      if (old.place.lat !== place.lat || old.place.lon !== place.lon) old.marker.setLatLng([place.lat, place.lon]);
      if (old.heading !== heading) old.marker.setIcon(icon(heading));
      this.shown.set(place.id, { marker: old.marker, place, heading });
    }
    // Heard long ago: paler.
    const now = Date.now() / 1000;
    for (const { marker, place } of this.shown.values()) {
      marker.setOpacity(Math.max(0.4, 1 - (0.6 * (now - place.seen)) / FADE_SECONDS));
    }
    for (const id of gone) {
      this.shown.get(id)!.marker.remove();
      this.shown.delete(id);
    }
    if (added) this.fit();
    this.tidyNames();
  }

  /** Where names would overlap, only the first one stays. */
  private tidyNames(): void {
    const taken: [number, number, number][] = [];
    for (const { marker, place } of this.shown.values()) {
      const { x, y } = this.map.latLngToContainerPoint(marker.getLatLng());
      const end = x + 14 + place.id.length * LETTER;
      const covered = taken.some(([left, right, top]) => x < right && end > left && Math.abs(y - top) < 13);
      if (!covered) taken.push([x, end, y]);
      marker.getTooltip()?.getElement()?.classList.toggle('covered', covered);
    }
  }

  private fit(): void {
    if (!this.follow || !this.root.clientWidth) return;
    if (!this.shown.size) {
      if (this.home) this.map.setView([this.home.lat, this.home.lon], 4, { animate: false });
      return;
    }
    const bounds = L.latLngBounds([...this.shown.values()].map((s) => s.marker.getLatLng()));
    if (this.home) bounds.extend([this.home.lat, this.home.lon]);
    this.map.fitBounds(bounds, { padding: [36, 36], maxZoom: 9, animate: false });
  }
}
