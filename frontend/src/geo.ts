// Distances and directions on the globe.
export interface Point { lat: number; lon: number }

const RAD = Math.PI / 180;
const EARTH_KM = 6371;

/** Middle of a locator square: JO70 or the smaller JO70FC. */
export function locatorCentre(locator: string): Point | null {
  if (!/^[A-R]{2}\d{2}([A-X]{2})?$/.test(locator)) return null;
  const code = (i: number): number => locator.charCodeAt(i) - 65;
  let lon = code(0) * 20 + Number(locator[2]) * 2 - 180;
  let lat = code(1) * 10 + Number(locator[3]) - 90;
  if (locator.length === 6) {
    lon += (code(4) + 0.5) / 12;
    lat += (code(5) + 0.5) / 24;
  } else {
    lon += 1;
    lat += 0.5;
  }
  return { lat, lon };
}

export function distanceKm(a: Point, b: Point): number {
  const h = Math.sin(((b.lat - a.lat) * RAD) / 2) ** 2
    + Math.cos(a.lat * RAD) * Math.cos(b.lat * RAD) * Math.sin(((b.lon - a.lon) * RAD) / 2) ** 2;
  return 2 * EARTH_KM * Math.asin(Math.min(1, Math.sqrt(h)));
}

export function bearing(a: Point, b: Point): number {
  const turn = (b.lon - a.lon) * RAD;
  const y = Math.sin(turn) * Math.cos(b.lat * RAD);
  const x = Math.cos(a.lat * RAD) * Math.sin(b.lat * RAD) - Math.sin(a.lat * RAD) * Math.cos(b.lat * RAD) * Math.cos(turn);
  return (Math.atan2(y, x) / RAD + 360) % 360;
}

export function kmText(km: number): string {
  return km < 10 ? `${km.toFixed(1)} km` : `${Math.round(km).toLocaleString('en-US')} km`;
}

/** The shortest way over the globe as [lat, lon] points, without a jump at 180°. */
export function shortestWay(a: Point, b: Point, steps = 64): [number, number][] {
  const vector = (p: Point): number[] => [
    Math.cos(p.lat * RAD) * Math.cos(p.lon * RAD), Math.cos(p.lat * RAD) * Math.sin(p.lon * RAD), Math.sin(p.lat * RAD),
  ];
  const from = vector(a);
  const to = vector(b);
  const angle = distanceKm(a, b) / EARTH_KM;
  if (angle < 1e-6 || Math.PI - angle < 1e-6) return [[a.lat, a.lon], [b.lat, b.lon]];
  const way: [number, number][] = [];
  let before = a.lon;
  for (let i = 0; i <= steps; i += 1) {
    const p = Math.sin((1 - i / steps) * angle) / Math.sin(angle);
    const q = Math.sin((i / steps) * angle) / Math.sin(angle);
    const [x, y, z] = from.map((value, k) => p * value + q * to[k]);
    let lon = Math.atan2(y, x) / RAD;
    lon += 360 * Math.round((before - lon) / 360);
    before = lon;
    way.push([Math.atan2(z, Math.hypot(x, y)) / RAD, lon]);
  }
  return way;
}
