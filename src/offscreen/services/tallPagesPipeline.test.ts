import { Canvas, createCanvas, ImageData as NodeImageData } from 'canvas';
import { beforeEach, describe, expect, it, vi } from 'vitest';

const W = 100, H = 1000;
vi.mock('../../db', () => ({ db: {
  images: { where: () => ({ equals: () => ({ first: async () => ({ id: 1, jobId: 1, rawImageBlob: new Blob(['tall'], { type: 'image/jpeg' }) }), primaryKeys: async () => [1] }) }), update: vi.fn(async () => 1) },
  translationJobs: { update: vi.fn(async () => 1), get: vi.fn(async () => ({ status: 'processing' })) },
  textBlocks: { where: () => ({ delete: async () => 0 }), bulkAdd: vi.fn(async () => 0) },
} }));
vi.mock('../../shared/pageHandoff', () => ({ takePage: async () => null }));
vi.mock('../utils/pngEncoder', () => ({ encodeCanvasFast: vi.fn(async () => new Blob(['done'])), isOpaqueImage: () => true }));
vi.mock('../utils/canvasTypesetting', async (original) => ({ ...await original<typeof import('../utils/canvasTypesetting')>(), renderTextBlocksBatch: vi.fn() }));

import { renderTextBlocksBatch } from '../utils/canvasTypesetting';
import { encodeCanvasFast } from '../utils/pngEncoder';
import { db } from '../../db';
import { PipelineOrchestrator } from './PipelineOrchestrator';

let page: Canvas;
/** A tall picture; what is drawn is a striped block, with a speech (a grey bar) in the rows of `speeches`. */
function tall(drawn: [number, number][], speeches: [number, number][]): Canvas {
  const canvas = createCanvas(W, H), ctx = canvas.getContext('2d');
  ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, W, H);
  ctx.fillStyle = '#000'; for (const [from, to] of drawn) for (let x = 0; x < W; x += 20) ctx.fillRect(x, from, 8, to - from);
  ctx.fillStyle = '#808080'; for (const [from, to] of speeches) ctx.fillRect(20, from, 60, to - from);
  return canvas;
}
async function decode(blob: Blob): Promise<Canvas> {
  const bytes = new Uint8Array(await blob.arrayBuffer());
  if (bytes[0] !== 0x42 || bytes[1] !== 0x4d) return page;
  const view = new DataView(bytes.buffer), width = view.getInt32(18, true), height = view.getInt32(22, true), stride = (width * 3 + 3) & ~3;
  const canvas = createCanvas(width, height), ctx = canvas.getContext('2d'), image = ctx.createImageData(width, height);
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) for (let c = 0; c < 4; c++) image.data[(y * width + x) * 4 + c] = c === 3 ? 255 : bytes[54 + (height - 1 - y) * stride + x * 3 + 2 - c];
  ctx.putImageData(image, 0, 0);
  return canvas;
}
const quad = (box: { x: number; y: number; w: number; h: number }) => [{ x: box.x, y: box.y }, { x: box.x + box.w, y: box.y }, { x: box.x + box.w, y: box.y + box.h }, { x: box.x, y: box.y + box.h }];
/** Reads the grey bars of a picture, and leaves out what it is told to. */
const read = vi.fn(async (buffer: ArrayBuffer, _tier: string, context: { across?: number; handled?: any[]; everyLine?: boolean }) => {
  const picture = await decode(new Blob([buffer]));
  const { data } = picture.getContext('2d').getImageData(50, 0, 1, picture.height);
  const boxes: { x: number; y: number; w: number; h: number }[] = [];
  for (let y = 0; y < picture.height; y++) {
    if (data[y * 4] !== 0x80) continue;
    const from = y; while (y < picture.height && data[y * 4] === 0x80) y++;
    boxes.push({ x: 20, y: from, w: 60, h: y - from });
  }
  const kept = boxes.filter((box) => (context.across === undefined || (box.y < context.across - 2 && box.y + box.h > context.across + 2))
    && !(context.handled ?? []).some((other) => box.y + box.h / 2 > other.y - 5 && box.y + box.h / 2 < other.y + other.h + 5));
  return { texts: kept.map((box) => `speech of ${box.h}`), boxes: kept, polygons: kept.map(quad), rawPolygons: kept.map(quad), directions: kept.map(() => 'h'), groupLineIndices: kept.map((_, i) => [i]) };
});
let atOnce = 0, most = 0;
const others: (() => void)[] = [];
const translate = vi.fn(async (texts: string[]) => {
  most = Math.max(most, ++atOnce);
  // Waits for the next piece's translation to begin, not for a fixed time: a busy computer needs longer.
  others.splice(0).forEach((go) => go());
  await Promise.race([new Promise<void>((resolve) => others.push(resolve)), new Promise((resolve) => setTimeout(resolve, 1200))]);
  atOnce--;
  return texts;
});
const pixel = (canvas: any, y: number): number[] => Array.from(canvas.getContext('2d').getImageData(50, y, 1, 1).data.slice(0, 3));
const RED = [255, 0, 0], GREY = [128, 128, 128];

describe('a very tall picture', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    most = 0;
    vi.spyOn(console, 'log').mockImplementation(() => {});
    vi.stubGlobal('createImageBitmap', async (blob: Blob) => Object.assign(await decode(blob), { close: () => {} }));
    vi.stubGlobal('OffscreenCanvas', class extends Canvas {});
    vi.stubGlobal('ImageData', NodeImageData);
    vi.stubGlobal('chrome', { runtime: { getManifest: () => ({ version: '1' }), sendMessage: vi.fn((message: any, answer?: (state: unknown) => void) =>
      (message.type === 'GET_POPUP_STATE' ? answer!({ bubbleMode: 'off', activeInpaintId: 'none', activeColorId: 'none', targetLang: 'en', sourceLang: 'auto', activeOcrId: 'v6-small' }) : Promise.resolve())) } });
    vi.mocked(renderTextBlocksBatch).mockImplementation((ctx: any, items: any[]) => items.map(({ polygon: [a, , c] }) => { ctx.fillStyle = '#f00'; ctx.fillRect(a.x, a.y, c.x - a.x, c.y - a.y); return null; }) as any);
  });
  const run = async (): Promise<any> => {
    const pipeline = new PipelineOrchestrator({
      ocrManager: { processImage: read }, translationManager: { processTranslation: translate },
      inpaintManager: { cleanup: async () => {}, eraseText: async (image: ArrayBuffer) => image }, bubbleManager: { destroy: async () => {} }, colorManager: { destroy: async () => {} },
    } as any);
    await pipeline.runPipeline(1);
    await pipeline.stored();
    return vi.mocked(encodeCanvasFast).mock.calls[0]?.[0];
  };

  it('is translated in pieces, each speech in its place, while other translations are on their way', async () => {
    page = tall([[20, 180], [300, 450], [700, 900]], [[80, 110], [350, 380], [800, 830]]);
    const result = await run();
    expect([result.width, result.height]).toEqual([W, H]);
    expect([95, 365, 815].map((y) => pixel(result, y))).toEqual([RED, RED, RED]);
    expect(pixel(result, 250)).toEqual([255, 255, 255]);
    expect(read).toHaveBeenCalledTimes(3);
    expect(read.mock.calls.every(([, , context]: any[]) => context.everyLine === true)).toBe(true);
    expect(most).toBeGreaterThan(1);
    expect(vi.mocked(db.images.update)).toHaveBeenCalledTimes(1);
  });

  it('keeps a speech whole that lies where a drawing had to be cut', async () => {
    page = tall([[0, H]], [[60, 90], [185, 215], [420, 450]]);
    // The least is drawn beside this speech, so the picture is cut through it.
    const ctx = page.getContext('2d'); ctx.fillStyle = '#fff'; ctx.fillRect(0, 199, 20, 2); ctx.fillRect(80, 199, 20, 2);
    const result = await run();
    expect([75, 186, 200, 214, 435].map((y) => pixel(result, y))).toEqual([RED, RED, RED, RED, RED]);
    const texts = translate.mock.calls.flatMap(([list]) => list);
    expect(texts.filter((text) => text === 'speech of 30')).toHaveLength(3);
    expect(texts).toHaveLength(3); // nobody translated a half
  });

  it('gets a short scream when the translator spells a long one out', async () => {
    page = tall([[20, 180], [700, 900]], [[80, 110], [800, 830]]);
    translate.mockImplementation(async (texts: string[]) => texts.map(() => 'Gwaaaaaaaaaaaaaaaaaaaaaaa!!'));
    await run();
    const drawn = vi.mocked(renderTextBlocksBatch).mock.calls.flatMap(([, items]: any) => items.map((item: any) => item.translation ?? item.translatedText ?? item.text));
    expect(drawn).toEqual(['Gwaaaa!!', 'Gwaaaa!!']);
  });

  it('is handed back as it is when there is no text', async () => {
    page = tall([[20, 180], [600, 800]], []);
    await run();
    expect(vi.mocked(encodeCanvasFast)).not.toHaveBeenCalled();
    expect(pixel(page, 100)).not.toEqual(GREY);
  });
});
