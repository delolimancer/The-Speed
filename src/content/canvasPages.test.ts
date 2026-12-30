import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

/** What a canvas shows, as one number: jsdom draws nothing. 0 is an empty canvas. */
const shown = new WeakMap<HTMLCanvasElement, number>();
const pictures = new Map<string, number>();
const thumbnailOf = (page: number) => new Uint8ClampedArray(24 * 24 * 4).map((_, i) => (page === 0 ? 0 : (i * page * 37) % 256));
let decode: () => Promise<void>;
let mod: typeof import('./canvasPages');

beforeEach(async () => {
  vi.resetModules();
  let made = 0;
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation(function (this: HTMLCanvasElement) {
    const canvas = this;
    return {
      save() {}, restore() {}, setTransform() {}, clearRect() {},
      drawImage: (source: any) => shown.set(canvas, source instanceof HTMLCanvasElement ? shown.get(source) ?? 0 : pictures.get(source.src) ?? 0),
      getImageData: () => ({ data: thumbnailOf(shown.get(canvas) ?? 0) }),
    } as any;
  } as any);
  vi.spyOn(HTMLCanvasElement.prototype, 'toDataURL').mockImplementation(function (this: HTMLCanvasElement) { return `data:image/png;base64,${btoa(`page ${shown.get(this)}`)}`; });
  URL.createObjectURL = vi.fn(() => `blob:https://reader.example/${++made}`);
  decode = async () => {};
  HTMLImageElement.prototype.decode = () => decode();
  mod = await import('./canvasPages');
});
afterEach(() => vi.restoreAllMocks());

const pageCanvas = (page: number) => {
  const canvas = document.createElement('canvas');
  canvas.width = 764; canvas.height = 1200;
  canvas.getBoundingClientRect = () => ({ left: 0, top: 0, right: 424, bottom: 664, width: 424, height: 664 }) as DOMRect;
  shown.set(canvas, page);
  return canvas;
};
const translation = (url: string, page: number) => { const link = new URL(url, 'https://x.example/').href; pictures.set(link, page); return link; };

describe('pages drawn on a canvas', () => {
  it('waits until something is drawn', () => {
    const canvas = pageCanvas(0);
    expect(mod.canvasPageUrl(canvas)).toBe('');
    expect(mod.hasNewPage(canvas)).toBe(false);
    shown.set(canvas, 1);
    expect(mod.hasNewPage(canvas)).toBe(true);
    expect(mod.canvasPageUrl(canvas)).toMatch(/^blob:/);
    expect(mod.hasNewPage(canvas)).toBe(false);
  });

  it('draws the translation, keeps the address of the page, and puts the original back', async () => {
    const canvas = pageCanvas(1);
    const page = mod.canvasPageUrl(canvas);
    expect(await mod.drawOnCanvas(canvas, page, translation('en.png', 2))).toBe(true);
    expect(shown.get(canvas)).toBe(2);
    expect(mod.canvasPageUrl(canvas)).toBe(page);
    expect(mod.hasNewPage(canvas)).toBe(false);
    pictures.set(page, 1);
    expect(await mod.drawOnCanvas(canvas, page, page)).toBe(true);
    expect(shown.get(canvas)).toBe(1);
  });

  it('never draws a translation over the next page of a reader with one canvas', async () => {
    const canvas = pageCanvas(1);
    const page = mod.canvasPageUrl(canvas);
    decode = async () => { shown.set(canvas, 3); }; // the reader turns the page meanwhile
    expect(await mod.drawOnCanvas(canvas, page, translation('en.png', 2))).toBe(false);
    expect(shown.get(canvas)).toBe(3);
    canvas.setAttribute('data-lat-translated', 'true');
    expect(mod.canvasPageUrl(canvas)).not.toBe(page);
    expect(canvas.hasAttribute('data-lat-translated')).toBe(false);
    expect(await mod.drawOnCanvas(canvas, page, translation('en.png', 2))).toBe(false);
  });

  it('knows a reader that draws its pages on canvases', () => {
    const [first, second] = [pageCanvas(1), pageCanvas(2)];
    document.body.replaceChildren(first);
    expect(mod.hasCanvasPages()).toBe(false);
    document.body.append(second);
    expect(mod.hasCanvasPages()).toBe(true);
    second.getBoundingClientRect = () => ({ height: 0 }) as DOMRect; // hidden
    expect(mod.hasCanvasPages()).toBe(false);
    document.body.replaceChildren();
  });

  it('gives the same page on a new canvas the same address', () => {
    expect(mod.canvasPageUrl(pageCanvas(5))).toBe(mod.canvasPageUrl(pageCanvas(5)));
    expect(mod.canvasPageUrl(pageCanvas(5))).not.toBe(mod.canvasPageUrl(pageCanvas(6)));
  });
});
