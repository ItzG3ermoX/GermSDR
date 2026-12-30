import { ColorMapName, makeColorMap } from './colormap';

// Top-to-bottom waterfall: newest row at top.
// u_head is the write pointer (0..1). Rows above head are newer, below are older.
// We flip v_uv.y so y=0 is top of screen = newest data.
const VERT_SRC = `#version 300 es
  in vec2 a_pos;
  out vec2 v_uv;

  void main() {
    // Map clip coords [-1,1] -> uv [0,1], but flip Y so top of screen = uv.y=0
    v_uv = vec2(a_pos.x * 0.5 + 0.5, 0.5 - a_pos.y * 0.5);
    gl_Position = vec4(a_pos, 0.0, 1.0);
  }
`;

// Fragment shader: palette colour of the strongest bin under each pixel, read
// with explicit texel fetches so nothing gets blurred.
const FRAG_SRC = `#version 300 es
  precision highp float;
  precision highp sampler2D;

  uniform sampler2D u_wf;
  uniform sampler2D u_lut;
  uniform float u_min;
  uniform float u_max;
  uniform float u_head;
  uniform sampler2D u_place; // per row: view start and view width as fractions
                             // of the frequency slice that row was recorded at
  uniform int u_rows;      // rows written so far (at most the ring size)
  uniform float u_rowPx;   // height of one row in device pixels
  uniform float u_height;  // viewport size in device pixels
  uniform float u_width;

  in vec2 v_uv;
  out vec4 fragColor;

  // Read one texel's dB value (decode from the 0..255 R channel encoding).
  float sampleDb(ivec2 sz, int xi, int yi) {
    xi = clamp(xi, 0, sz.x - 1);
    yi = ((yi % sz.y) + sz.y) % sz.y;   // wrap time (ring buffer)
    return texelFetch(u_wf, ivec2(xi, yi), 0).r * 200.0 - 160.0;
  }

  void main() {
    ivec2 sz = textureSize(u_wf, 0);
    // A row is always a whole number of pixels: no uneven, blurred lines.
    int age = int((u_height - gl_FragCoord.y) / u_rowPx);
    if (age >= u_rows) {
      fragColor = texture(u_lut, vec2(0.0, 0.5));
      return;
    }

    // Whole rows back from the newest one; sampleDb wraps around the ring.
    int yi = int(round(u_head * float(sz.y))) - age;

    // Every row is drawn at its true frequencies, so the history stays right
    // while the view moves or zooms. Not recorded there: the palette's floor.
    vec2 place = texelFetch(u_place, ivec2(0, ((yi % sz.y) + sz.y) % sz.y), 0).rg;
    float freqX = place.r + v_uv.x * place.g;
    if (freqX < 0.0 || freqX > 1.0) {
      fragColor = texture(u_lut, vec2(0.0, 0.5));
      return;
    }

    // PEAK (max-hold) sampling along frequency -- the key to a SHARP waterfall.
    // Several FFT bins can fall under one screen pixel; if we blended them
    // (bilinear) a 1-bin-wide carrier would be averaged into a soft grey blob.
    // Instead we take the MAX dB over exactly the bins this pixel covers, so a
    // narrow signal stays a crisp, full-brightness line -- like KiwiSDR.
    float fx = freqX * float(sz.x);                   // bin coordinate at pixel centre
    float binsPerPixel = place.g * float(sz.x) / u_width;
    int span = clamp(int(ceil(binsPerPixel)), 1, 64);
    float db = -200.0;
    int x0 = int(floor(fx - 0.5 * float(span)));
    for (int k = 0; k < 64; k++) {
      if (k >= span) break;
      db = max(db, sampleDb(sz, x0 + k, yi));
    }

    float t = clamp((db - u_min) / max(0.001, u_max - u_min), 0.0, 1.0);
    fragColor = texture(u_lut, vec2(t, 0.5));
  }
`;

// Bins arrive already quantised by the backend (uint8, db = byte/255*200 - 160),
// matching the shader's decode (r * 200 - 160).

function compileShader(gl: WebGL2RenderingContext, type: number, source: string): WebGLShader {
  const shader = gl.createShader(type);
  if (!shader) throw new Error('failed to create WebGL shader');
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const message = gl.getShaderInfoLog(shader) ?? 'unknown shader compile error';
    gl.deleteShader(shader);
    throw new Error(message);
  }
  return shader;
}

function buildProgram(gl: WebGL2RenderingContext): WebGLProgram {
  const program = gl.createProgram();
  if (!program) throw new Error('failed to create WebGL program');
  const vert = compileShader(gl, gl.VERTEX_SHADER, VERT_SRC);
  const frag = compileShader(gl, gl.FRAGMENT_SHADER, FRAG_SRC);
  gl.attachShader(program, vert);
  gl.attachShader(program, frag);
  gl.linkProgram(program);
  gl.deleteShader(vert);
  gl.deleteShader(frag);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    const message = gl.getProgramInfoLog(program) ?? 'unknown WebGL link error';
    gl.deleteProgram(program);
    throw new Error(message);
  }
  return program;
}

// Twice a 4K screen; more columns cost memory and show nothing.
const MAX_COLUMNS = 8192;

export class WaterfallRenderer {
  private gl: WebGL2RenderingContext;
  private program: WebGLProgram;
  private wfTex: WebGLTexture;
  private lutTex: WebGLTexture;
  private vao: WebGLVertexArrayObject;
  private quadBuffer!: WebGLBuffer;
  private rowBuffer: Uint8Array;
  private writeRow = 0;
  private shown?: [number, number, number, number]; // what draw() was last given
  private readonly listeners = new AbortController();
  private readonly sourceWidth: number;
  private readonly textureWidth: number;
  private readonly height: number;

  zoom = 1.0; // what the user asked for; the server renders that slice

  // Slice each row was recorded at, and where it lands in the current view.
  private readonly rowCenter: Float64Array;
  private readonly rowRate: Float64Array;
  private readonly placement: Float32Array;
  private readonly placeTex: WebGLTexture;

  // The user zoomed. anchorX is the screen fraction (0..1) that should stay
  // under the cursor or the pinch.
  onViewChange?: (zoom: number, anchorX?: number) => void;

  // Notified whenever the zoom level changes for ANY reason (wheel, pinch, or
  // a programmatic setZoom from the slider). The UI uses this to keep the zoom
  // slider in sync with mouse-wheel zooming -- they are the same single zoom.
  onZoomChange?: (zoom: number) => void;

  // Min / max zoom, shared by the wheel, pinch and the slider so all three map
  // to the exact same range.
  static readonly MIN_ZOOM = 1;
  static readonly MAX_ZOOM = 64;

  // One row per screen pixel, so enough rows for a 4K screen (~1 min at 36/s).
  constructor(private readonly canvas: HTMLCanvasElement, fftSize: number, historyRows = 2048) {
    const gl = canvas.getContext('webgl2', {
      alpha: false, antialias: false, depth: false, stencil: false,
      powerPreference: 'high-performance',
    });
    if (!gl) throw new Error('WebGL 2.0 is required for the SDR waterfall');

    this.gl = gl;
    this.sourceWidth = fftSize;
    this.textureWidth = Math.min(fftSize, MAX_COLUMNS, Number(gl.getParameter(gl.MAX_TEXTURE_SIZE)));
    this.height = historyRows;
    this.rowBuffer = new Uint8Array(this.textureWidth);
    this.rowCenter = new Float64Array(historyRows);
    this.rowRate = new Float64Array(historyRows);
    this.placement = new Float32Array(historyRows * 2);
    this.program = buildProgram(gl);
    this.vao = this.createQuad();
    this.wfTex = this.createWaterfallTexture();
    this.lutTex = this.createLutTexture('spectrum');
    this.placeTex = this.createPlacementTexture();
    this.bindStaticUniforms();
    this.setupZoomPan();
  }

  private setupZoomPan(): void {
    const canvas = this.canvas;
    // Removed in destroy(): the canvas outlives the renderer (FFT-size change),
    // and a leftover renderer would keep zooming with its own stale state.
    const { signal } = this.listeners;

    // Mouse wheel: zoom in/out around the frequency under the cursor.
    canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      const rect = canvas.getBoundingClientRect();
      const anchorX = Math.min(1, Math.max(0, (e.clientX - rect.left) / Math.max(1, rect.width)));
      this.setZoom(this.zoom * (e.deltaY < 0 ? 1.25 : 0.8), anchorX);
    }, { passive: false, signal });

    // Touch pinch zoom around the pinch midpoint.
    let lastTouchDist = 0;
    let lastTouchMidX = 0.5;
    canvas.addEventListener('touchstart', (e) => {
      if (e.touches.length === 2) {
        const dx = e.touches[0].clientX - e.touches[1].clientX;
        lastTouchDist = Math.abs(dx);
        const rect = canvas.getBoundingClientRect();
        const mid = (e.touches[0].clientX + e.touches[1].clientX) / 2;
        lastTouchMidX = Math.min(1, Math.max(0, (mid - rect.left) / Math.max(1, rect.width)));
      }
    }, { passive: true, signal });
    canvas.addEventListener('touchmove', (e) => {
      if (e.touches.length === 2) {
        const dx = e.touches[0].clientX - e.touches[1].clientX;
        const dist = Math.abs(dx);
        if (lastTouchDist > 0) this.setZoom(this.zoom * (dist / lastTouchDist), lastTouchMidX);
        lastTouchDist = dist;
      }
    }, { passive: true, signal });
  }

  // Single source of truth for changing zoom. Called by the mouse wheel, touch
  // pinch AND the UI zoom slider -- they are all the same zoom. Clamps to the
  // shared range, updates the backend view (zoom only, pan kept by backend) and
  // notifies the UI via onZoomChange so the slider tracks wheel/pinch zooming.
  //
  // Zoom narrows the visible span. The zoom window keeps its current centre
  // (pan) -- the backend owns pan and only moves it when the tuned signal
  // reaches the window edge -- so zooming in does NOT recentre on the tuned
  // signal: it stays put where you clicked.
  setZoom(next: number, anchorX?: number): void {
    const z = Math.max(WaterfallRenderer.MIN_ZOOM,
                       Math.min(WaterfallRenderer.MAX_ZOOM, next));
    if (z === this.zoom) return;
    this.zoom = z;
    this.onViewChange?.(this.zoom, anchorX);
    this.onZoomChange?.(this.zoom);
  }

  /** Add the newest row, recorded at `rate` Hz around `center`. */
  pushRow(bins: Uint8Array, center: number, rate: number): void {
    if (bins.length !== this.sourceWidth) return;
    const gl = this.gl;
    if (this.textureWidth === this.sourceWidth) {
      // Common case: texture holds the full FFT width -> straight copy.
      this.rowBuffer.set(bins);
    } else {
      // GPU texture-width cap: peak-reduce groups of bins. The uint8 encoding
      // is monotonic in dB, so taking max bytes is the same as max dB.
      for (let i = 0; i < this.textureWidth; i++) {
        const start = Math.floor((i * this.sourceWidth) / this.textureWidth);
        const end = Math.max(start + 1, Math.floor(((i + 1) * this.sourceWidth) / this.textureWidth));
        let value = 0;
        for (let j = start; j < end; j++) {
          if (bins[j] > value) value = bins[j];
        }
        this.rowBuffer[i] = value;
      }
    }
    gl.bindTexture(gl.TEXTURE_2D, this.wfTex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, this.writeRow % this.height,
      this.textureWidth, 1, gl.RED, gl.UNSIGNED_BYTE, this.rowBuffer);
    this.rowCenter[this.writeRow % this.height] = center;
    this.rowRate[this.writeRow % this.height] = rate;
    this.writeRow += 1;
  }

  /** Show `rate` Hz around `center`. */
  draw(dbMin: number, dbMax: number, center: number, rate: number): void {
    this.shown = [dbMin, dbMax, center, rate];
    const gl = this.gl;
    this.resize();
    gl.viewport(0, 0, gl.drawingBufferWidth, gl.drawingBufferHeight);
    gl.useProgram(this.program);
    gl.bindVertexArray(this.vao);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.wfTex);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.lutTex);

    gl.uniform1f(gl.getUniformLocation(this.program, 'u_min'), dbMin);
    gl.uniform1f(gl.getUniformLocation(this.program, 'u_max'), dbMax);
    // Newest row is the last one written (writeRow - 1); top of screen maps
    // to it. The old write-pointer value showed the oldest/empty row on top.
    const headRow = (this.writeRow - 1 + this.height) % this.height;
    gl.uniform1f(gl.getUniformLocation(this.program, 'u_head'), headRow / this.height);
    // Worked out here in 64-bit: a GPU float cannot hold 1 GHz to the Hz.
    const rows = Math.min(this.writeRow, this.height);
    for (let i = 0; i < rows; i++) {
      const start = center - rate / 2 - (this.rowCenter[i] - this.rowRate[i] / 2);
      this.placement[2 * i] = start / this.rowRate[i];
      this.placement[2 * i + 1] = rate / this.rowRate[i];
    }
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this.placeTex);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 1, this.height, gl.RG, gl.FLOAT, this.placement);
    gl.activeTexture(gl.TEXTURE0);
    gl.uniform1f(gl.getUniformLocation(this.program, 'u_width'), gl.drawingBufferWidth);
    gl.uniform1f(gl.getUniformLocation(this.program, 'u_height'), gl.drawingBufferHeight);
    const rowPx = this.rowPixels();
    gl.uniform1f(gl.getUniformLocation(this.program, 'u_rowPx'), rowPx);
    gl.uniform1i(gl.getUniformLocation(this.program, 'u_rows'), rows);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }

  private rowPixels(): number {
    return Math.max(1, Math.round((window.devicePixelRatio || 1) / 1.5));
  }

  /** The picture as it is now, without the part that is still empty. */
  snapshot(): Promise<Blob> | undefined {
    if (!this.shown || !this.writeRow) return undefined;
    // The browser clears a WebGL picture once it was shown: draw it again and
    // copy it at once.
    this.draw(...this.shown);
    const copy = document.createElement('canvas');
    copy.width = this.canvas.width;
    copy.height = Math.min(this.canvas.height, Math.min(this.writeRow, this.height) * this.rowPixels());
    copy.getContext('2d')!.drawImage(this.canvas, 0, 0);
    return new Promise((resolve, reject) => {
      copy.toBlob((blob) => (blob ? resolve(blob) : reject(new Error('no picture'))), 'image/png');
    });
  }

  setColorMap(name: ColorMapName): void {
    const gl = this.gl;
    gl.deleteTexture(this.lutTex);
    this.lutTex = this.createLutTexture(name);
  }

  destroy(): void {
    this.listeners.abort();
    const gl = this.gl;
    gl.deleteTexture(this.wfTex);
    gl.deleteTexture(this.lutTex);
    gl.deleteTexture(this.placeTex);
    gl.deleteVertexArray(this.vao);
    gl.deleteBuffer(this.quadBuffer);
    gl.deleteProgram(this.program);
  }

  private resize(): void {
    const ratio = window.devicePixelRatio || 1;
    const width = Math.max(1, Math.floor(this.canvas.clientWidth * ratio));
    const height = Math.max(1, Math.floor(this.canvas.clientHeight * ratio));
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
    }
  }

  private bindStaticUniforms(): void {
    const gl = this.gl;
    gl.useProgram(this.program);
    gl.uniform1i(gl.getUniformLocation(this.program, 'u_wf'), 0);
    gl.uniform1i(gl.getUniformLocation(this.program, 'u_lut'), 1);
    gl.uniform1i(gl.getUniformLocation(this.program, 'u_place'), 2);
  }

  private createQuad(): WebGLVertexArrayObject {
    const gl = this.gl;
    const vao = gl.createVertexArray();
    const buffer = gl.createBuffer();
    if (!vao || !buffer) throw new Error('failed to create WebGL quad');
    this.quadBuffer = buffer;
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    const location = gl.getAttribLocation(this.program, 'a_pos');
    gl.enableVertexAttribArray(location);
    gl.vertexAttribPointer(location, 2, gl.FLOAT, false, 0, 0);
    return vao;
  }

  private createWaterfallTexture(): WebGLTexture {
    const gl = this.gl;
    const texture = gl.createTexture();
    if (!texture) throw new Error('failed to create waterfall texture');
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.R8, this.textureWidth, this.height);
    // NEAREST: the fragment shader does its own bilinear-in-frequency /
    // nearest-in-time sampling via texelFetch (which ignores GL filtering),
    // so we don't want a second round of hardware filtering on top.
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return texture;
  }

  private createPlacementTexture(): WebGLTexture {
    const gl = this.gl;
    const texture = gl.createTexture();
    if (!texture) throw new Error('failed to create placement texture');
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RG32F, 1, this.height);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    return texture;
  }

  private createLutTexture(name: ColorMapName): WebGLTexture {
    const gl = this.gl;
    const texture = gl.createTexture();
    if (!texture) throw new Error('failed to create LUT texture');
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 256, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, makeColorMap(name));
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return texture;
  }
}
