// Well-known fixed frequencies (Region 1) for the labels above the ruler, and
// the bands offered in the panel. Broadcasters are left out on purpose: they
// change frequency with every season. Listeners add their own labels instead.

export type LabelKind = 'time' | 'aero' | 'marine' | 'digital' | 'ham' | 'cb' | 'weather' | 'spy' | 'own';

export interface StationLabel {
  freq: number; // Hz, where the label points
  name: string;
  mode: string;
  kind: LabelKind;
  info?: string;
  tune?: number; // Hz to tune to, when that is not `freq` (fax, teletype)
}

const list = (
  kind: LabelKind, mode: string, name: string, info: string, khz: number[], tuneOffsetHz = 0,
): StationLabel[] => khz.map((f) => {
  const freq = Math.round(f * 1000);
  return { freq, name, mode, kind, info, ...(tuneOffsetHz && { tune: freq + tuneOffsetHz }) };
});

const channels = (first: number, count: number, step: number): number[] =>
  Array.from({ length: count }, (_, i) => first + i * step);

export const STATIONS: StationLabel[] = [
  ...list('time', 'am', 'WWV', 'Time signal, USA', [5000, 10000, 15000, 20000]),
  ...list('time', 'cw', 'RWM', 'Time signal, Moscow', [4996, 9996, 14996]),
  ...list('time', 'usb', 'CHU', 'Time signal, Canada', [3330, 7850, 14670]),

  ...list('aero', 'usb', 'Shannon VOLMET', 'Aviation weather, Ireland', [3413, 5505, 8957, 13264]),
  ...list('aero', 'usb', 'RAF VOLMET', 'Aviation weather, UK', [5450, 11253]),
  ...list('aero', 'am', 'Emergency', 'Aviation emergency frequency', [121500]),
  ...list('aero', 'am', 'ACARS', 'Aircraft data', [131525, 131725]),

  ...list('weather', 'usb', 'FAX DWD', 'Weather charts, Germany', [3855, 7880, 13882.5], -1900),
  ...list('weather', 'usb', 'RTTY DWD', 'Weather teletype, Germany', [4583, 7646, 10100.8, 11039, 14467.3], -1000),

  ...list('digital', 'usb', 'FT8', 'Amateur digital mode', [1840, 3573, 7074, 10136, 14074, 18100, 21074, 24915, 28074, 50313, 144174]),
  ...list('digital', 'usb', 'WSPR', 'Amateur propagation beacons', [1836.6, 3568.6, 7038.6, 10138.7, 14095.6, 18104.6, 21094.6, 24924.6, 28124.6]),
  ...list('digital', 'nfm', 'APRS', 'Amateur position reports', [144800]),

  ...list('ham', 'usb', 'SSTV', 'Amateur pictures', [14230, 21340, 28680]),
  ...list('ham', 'cw', 'IBP', 'Amateur beacons', [14100, 18110, 21150, 24930, 28200]),
  ...list('ham', 'usb', 'SSB calling', '2 m calling frequency', [144300]),
  ...list('ham', 'nfm', 'FM calling', 'Amateur calling channel', [145500, 433500]),
  ...list('ham', 'nfm', 'ISS', 'Space station, amateur radio', [145800]),

  ...list('marine', 'usb', 'DSC', 'Ship distress calls', [2187.5, 4207.5, 6312, 8414.5, 12577, 16804.5], -1700),
  ...list('marine', 'nfm', 'CH 16', 'Ship calling and distress', [156800]),
  ...list('marine', 'nfm', 'AIS', 'Ship positions', [161975, 162025]),

  ...list('spy', 'usb', 'UVB-76', 'The Buzzer, Russia', [4625]),
  ...list('spy', 'usb', 'The Pip', 'Russia, by night / by day', [3756, 5448]),

  ...list('cb', 'nfm', 'CB 9', 'CB emergency channel', [27065]),
  ...list('cb', 'nfm', 'CB 19', 'CB road channel', [27185]),
  ...channels(446006.25, 16, 12.5).flatMap((f, i) => list('cb', 'nfm', `PMR ${i + 1}`, 'Licence-free radios', [f])),
  ...list('digital', 'nfm', 'ISM 433', 'Remote controls and sensors', [433920]),
];

export interface BandChoice {
  name: string;
  freq: number;
  mode: string;
}

const M = 1_000_000;
export const BAND_CHOICES: Record<string, BandChoice[]> = {
  Broadcast: [
    { name: 'MW', freq: 0.999 * M, mode: 'am' },
    { name: '49 m', freq: 6.05 * M, mode: 'am' },
    { name: '41 m', freq: 7.3 * M, mode: 'am' },
    { name: '31 m', freq: 9.65 * M, mode: 'am' },
    { name: '25 m', freq: 11.85 * M, mode: 'am' },
    { name: '19 m', freq: 15.35 * M, mode: 'am' },
    { name: '16 m', freq: 17.7 * M, mode: 'am' },
    { name: 'FM', freq: 99.7 * M, mode: 'wbfm' },
  ],
  Amateur: [
    { name: '160 m', freq: 1.9 * M, mode: 'lsb' },
    { name: '80 m', freq: 3.7 * M, mode: 'lsb' },
    { name: '40 m', freq: 7.1 * M, mode: 'lsb' },
    { name: '30 m', freq: 10.12 * M, mode: 'cw' },
    { name: '20 m', freq: 14.2 * M, mode: 'usb' },
    { name: '17 m', freq: 18.13 * M, mode: 'usb' },
    { name: '15 m', freq: 21.2 * M, mode: 'usb' },
    { name: '12 m', freq: 24.95 * M, mode: 'usb' },
    { name: '10 m', freq: 28.5 * M, mode: 'usb' },
    { name: '6 m', freq: 50.15 * M, mode: 'usb' },
    { name: '2 m', freq: 145.5 * M, mode: 'nfm' },
    { name: '70 cm', freq: 433.5 * M, mode: 'nfm' },
  ],
  Other: [
    { name: 'CB', freq: 27.185 * M, mode: 'nfm' },
    { name: 'Airband', freq: 124 * M, mode: 'am' },
    { name: 'Marine', freq: 156.8 * M, mode: 'nfm' },
    { name: 'PMR', freq: 446.00625 * M, mode: 'nfm' },
  ],
};

/** Step buttons, small to large, in Hz. */
export function tuningSteps(mode: string, freq: number): [number, number, number] {
  if (mode === 'wbfm') return [10_000, 100_000, 1_000_000];
  if (mode === 'nfm') return [1_000, 12_500, 25_000];
  if (mode === 'am') return freq < 1_700_000 ? [100, 1_000, 9_000] : [100, 1_000, 5_000];
  return [10, 100, 1_000];
}
