/**
 * Lat native variant (speed): text measurement by scaling.
 *
 * Page layout is a search over font sizes: every probe set `ctx.font` and measured the same words again, thousands of
 * canvas calls per page (60 % of the JavaScript time). With `textRendering = 'geometricPrecision'` glyph advances are
 * not hinted or rounded, so a string's metrics are proportional to the font size. Each string is measured once per
 * font face at REF_SIZE and scaled; the context also draws with geometricPrecision, so what is drawn matches what was
 * measured.
 *
 * `useFastTextMetrics(ctx)` shadows `font` and `measureText` on that one context. The real font is only set before a
 * draw call.
 */
type Ctx = OffscreenCanvasRenderingContext2D;
interface FaceMetrics { probe: string; strings: Map<string, Float64Array> }
interface ParsedFont { face: FaceMetrics; scale: number }

const REF_SIZE = 256;
const FIELDS = ['width', 'actualBoundingBoxLeft', 'actualBoundingBoxRight', 'actualBoundingBoxAscent', 'actualBoundingBoxDescent',
  'fontBoundingBoxAscent', 'fontBoundingBoxDescent'] as const;
const MAX_STRINGS = 20000;

const faces = new Map<string, FaceMetrics>();
const parsed = new Map<string, ParsedFont | null>();
let probeCtx: Ctx | null = null;
let probeFont = '';
let strings = 0;
let watching = false;

function reset(): void {
  faces.clear();
  parsed.clear();
  strings = 0;
  probeFont = '';
}

/** Metrics are kept only while the document's fonts are loaded and unchanged. */
function fontsSettled(): boolean {
  const fonts = (globalThis as { document?: { fonts?: FontFaceSet } }).document?.fonts;
  if (!fonts) return false;
  if (!watching) {
    watching = true;
    for (const event of ['loading', 'loadingdone', 'loadingerror']) fonts.addEventListener(event, reset);
  }
  return fonts.status === 'loaded';
}

function parse(font: string): ParsedFont | null {
  let hit = parsed.get(font);
  if (hit === undefined) {
    const m = /^(.*?)(\d*\.?\d+(?:e[+-]?\d+)?)px(?:\/\S+)?\s+(.+)$/s.exec(font);
    if (!m || !(Number(m[2]) > 0)) hit = null;
    else {
      const key = `${m[1]}|${m[3]}`;
      let face = faces.get(key);
      if (!face) faces.set(key, face = { probe: `${m[1]}${REF_SIZE}px ${m[3]}`, strings: new Map() });
      hit = { face, scale: Number(m[2]) / REF_SIZE };
    }
    if (parsed.size > 20000) parsed.clear();
    parsed.set(font, hit);
  }
  return hit;
}

function reference(face: FaceMetrics, text: string): Float64Array {
  let v = face.strings.get(text);
  if (!v) {
    if (!probeCtx) {
      probeCtx = new OffscreenCanvas(1, 1).getContext('2d') as Ctx;
      probeCtx.textRendering = 'geometricPrecision';
    }
    if (probeFont !== face.probe) {
      probeCtx.font = face.probe;
      probeFont = face.probe;
    }
    const m = probeCtx.measureText(text) as unknown as Record<string, number>;
    v = Float64Array.from(FIELDS, (name) => m[name]);
    if (++strings > MAX_STRINGS) {
      for (const f of faces.values()) f.strings.clear();
      strings = 1;
    }
    face.strings.set(text, v);
  }
  return v;
}

class ScaledMetrics {
  readonly width: number;
  private ink: TextMetrics | null | undefined;
  private readonly text: string;
  private readonly v: Float64Array;
  private readonly scale: number;
  private readonly inkOf: (text: string) => TextMetrics | null;
  constructor(text: string, v: Float64Array, scale: number, inkOf: (text: string) => TextMetrics | null) {
    this.text = text;
    this.v = v;
    this.scale = scale;
    this.inkOf = inkOf;
    this.width = v[0] * scale;
  }
  private at(i: number): number {
    if (this.ink === undefined) this.ink = this.inkOf(this.text);
    return this.ink ? (this.ink as unknown as Record<string, number>)[FIELDS[i]] : this.v[i] * this.scale;
  }
  get actualBoundingBoxLeft(): number { return this.at(1); }
  get actualBoundingBoxRight(): number { return this.at(2); }
  get actualBoundingBoxAscent(): number { return this.at(3); }
  get actualBoundingBoxDescent(): number { return this.at(4); }
  get fontBoundingBoxAscent(): number { return this.at(5); }
  get fontBoundingBoxDescent(): number { return this.at(6); }
}

/**
 * Makes one canvas context measure text by scaling (see the file comment).
 *
 * @param ctx - Page or scratch context; left as it is when a feature is missing.
 * @returns The same context.
 */
export function useFastTextMetrics<T extends Ctx>(ctx: T): T {
  if (!ctx || !('textRendering' in ctx) || !fontsSettled()) return ctx;
  const proto = Object.getPrototypeOf(ctx) as object;
  const fontProp = Object.getOwnPropertyDescriptor(proto, 'font');
  if (!fontProp?.get || !fontProp.set) return ctx;
  ctx.textRendering = 'geometricPrecision';
  const native = { measureText: ctx.measureText, fillText: ctx.fillText, strokeText: ctx.strokeText, save: ctx.save, restore: ctx.restore };
  let font = fontProp.get.call(ctx) as string;
  let applied = font;
  const stack: string[] = [];
  const apply = (): void => {
    if (applied !== font) {
      fontProp.set!.call(ctx, font);
      applied = font;
    }
  };
  const plain = (): boolean => ctx.textBaseline === 'alphabetic' && (ctx.textAlign === 'left' || ctx.textAlign === 'start')
    && (ctx.letterSpacing ?? '0px') === '0px' && (ctx.wordSpacing ?? '0px') === '0px' && ctx.direction !== 'rtl';
  /** Ink extents depend on alignment and baseline (the width does not): anything but left / alphabetic is measured. */
  const inkOf = (text: string): TextMetrics | null => {
    if (plain()) return null;
    apply();
    return native.measureText.call(ctx, text);
  };
  Object.defineProperties(ctx, {
    font: { configurable: true, get: () => font, set: (value: string) => { font = String(value); } },
    measureText: {
      configurable: true,
      value: (text: string): TextMetrics => {
        const p = fontsSettled() ? parse(font) : null;
        if (!p) {
          apply();
          return native.measureText.call(ctx, text);
        }
        return new ScaledMetrics(text, reference(p.face, text), p.scale, inkOf) as unknown as TextMetrics;
      },
    },
    fillText: { configurable: true, value: (...a: Parameters<Ctx['fillText']>) => { apply(); native.fillText.apply(ctx, a); } },
    strokeText: { configurable: true, value: (...a: Parameters<Ctx['strokeText']>) => { apply(); native.strokeText.apply(ctx, a); } },
    save: { configurable: true, value: () => { apply(); stack.push(font); native.save.call(ctx); } },
    restore: { configurable: true, value: () => { native.restore.call(ctx); if (stack.length) font = applied = stack.pop()!; } },
  });
  return ctx;
}
