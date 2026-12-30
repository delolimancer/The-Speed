import { Canvas, createCanvas, ImageData as NodeImageData } from 'canvas';
import { beforeEach, describe, expect, it, vi } from 'vitest';

const W = 200, H = 300;
/** The pictures beside each page, as the background would hand them over. */
const beside = vi.hoisted(() => new Map<string, Blob>());

vi.mock('../../db', () => {
  const pages: Record<number, string> = { 1: 'upper', 2: 'lower' };
  let asked = 0;
  return { db: {
    images: { where: () => ({ equals: (id: number) => { asked = id; return { first: async () => ({ id: asked, jobId: id, rawImageBlob: new Blob([pages[id]], { type: 'image/jpeg' }) }), primaryKeys: async () => [id] }; } }), update: vi.fn(async () => 1) },
    translationJobs: { update: vi.fn(async () => 1), get: vi.fn(async () => ({ status: 'processing' })) },
    textBlocks: { where: () => ({ delete: async () => 0 }), bulkAdd: vi.fn(async () => 0) },
  } };
});
vi.mock('../../shared/pageHandoff', () => ({ takePage: async (key: number | string) => beside.get(String(key)) ?? null }));
vi.mock('../utils/pngEncoder', () => ({ encodeCanvasFast: vi.fn(async () => new Blob(['done'])), isOpaqueImage: () => true }));
vi.mock('../utils/canvasTypesetting', async (original) => ({ ...await original<typeof import('../utils/canvasTypesetting')>(), renderTextBlocksBatch: vi.fn() }));

import { renderTextBlocksBatch } from '../utils/canvasTypesetting';
import { encodeCanvasFast } from '../utils/pngEncoder';
import { PipelineOrchestrator } from './PipelineOrchestrator';

/** Paper with the sides of a balloon that goes on in the other picture. */
function slice(from: number, to: number): Canvas {
  const canvas = createCanvas(W, H), ctx = canvas.getContext('2d');
  ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, W, H);
  ctx.fillStyle = '#000'; for (const x of [40, 156]) ctx.fillRect(x, from, 4, to - from);
  return canvas;
}
const pictures: Record<string, Canvas> = { upper: slice(240, H), lower: slice(0, 60), blank: slice(0, 0) };
async function decode(blob: Blob): Promise<Canvas> {
  const bytes = new Uint8Array(await blob.arrayBuffer());
  if (bytes[0] !== 0x42 || bytes[1] !== 0x4d) return pictures[new TextDecoder().decode(bytes)];
  const view = new DataView(bytes.buffer), width = view.getInt32(18, true), height = view.getInt32(22, true), stride = (width * 3 + 3) & ~3;
  const canvas = createCanvas(width, height), ctx = canvas.getContext('2d'), image = ctx.createImageData(width, height);
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) for (let c = 0; c < 4; c++) {
    image.data[(y * width + x) * 4 + c] = c === 3 ? 255 : bytes[54 + (height - 1 - y) * stride + x * 3 + 2 - c];
  }
  ctx.putImageData(image, 0, 0);
  return canvas;
}

const quad = ({ x, y, w, h }: { x: number; y: number; w: number; h: number }) => [{ x, y }, { x: x + w, y }, { x: x + w, y: y + h }, { x, y: y + h }];
/** A result of the reader; the joined picture holds one speech across the cut, every page one of its own. */
const read = vi.fn(async (_buffer: ArrayBuffer, _tier: string, context: { across?: number }) => {
  const box = context.across !== undefined ? { x: 60, y: context.across - 30, w: 80, h: 50 } : { x: 60, y: 100, w: 80, h: 30 };
  return { texts: [context.across !== undefined ? 'across' : 'own'], boxes: [box], polygons: [quad(box)], rawPolygons: [quad(box)], directions: ['h'], groupLineIndices: [[0]] };
});
const translate = vi.fn(async (texts: string[]) => texts.map((text) => text.toUpperCase()));

const orchestrator = (): PipelineOrchestrator => new PipelineOrchestrator({
  ocrManager: { processImage: read }, translationManager: { processTranslation: translate },
  inpaintManager: { cleanup: async () => {}, eraseText: async (image: ArrayBuffer) => image }, bubbleManager: { destroy: async () => {} }, colorManager: { destroy: async () => {} },
} as any);
const pixel = (canvas: any, x: number, y: number): number[] => Array.from(canvas.getContext('2d').getImageData(x, y, 1, 1).data.slice(0, 3));

describe('a speech across the cut between two pictures', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    beside.clear();
    vi.stubGlobal('createImageBitmap', async (blob: Blob) => Object.assign(await decode(blob), { close: () => {} }));
    vi.stubGlobal('OffscreenCanvas', class extends Canvas {});
    vi.stubGlobal('ImageData', NodeImageData);
    vi.stubGlobal('chrome', { runtime: {
      getManifest: () => ({ version: '1' }),
      sendMessage: vi.fn((message: any, answer?: (state: unknown) => void) => {
        if (message.type === 'GET_POPUP_STATE') return answer!({ bubbleMode: 'off', activeInpaintId: 'none', activeColorId: 'none', targetLang: 'en', sourceLang: 'ja', activeOcrId: 'v6-small' });
        return Promise.resolve(message.type === 'GET_NEIGHBOUR_PAGE' ? { status: 'success' } : undefined);
      }),
    } });
    // The translation of a text is a red block over its place.
    vi.mocked(renderTextBlocksBatch).mockImplementation((ctx: any, items: any[]) => items.map(({ polygon: [a, , c] }) => {
      ctx.fillStyle = '#f00'; ctx.fillRect(a.x, a.y, c.x - a.x, c.y - a.y);
      return null;
    }) as any);
  });

  it('is translated once and drawn into both of them, each getting its part', async () => {
    beside.set('1:below', new Blob(['lower'])); beside.set('2:above', new Blob(['upper']));
    const pipeline = orchestrator();
    await pipeline.runPipeline(1, undefined, false, { url: 'a', below: 'b' });
    await pipeline.runPipeline(2, undefined, false, { url: 'b', above: 'a' });

    expect(translate.mock.calls.map(([texts]) => texts)).toEqual([['across'], ['own'], ['own']]);
    // Each page is told which speech is not its own, in its own coordinates.
    const told = read.mock.calls.map(([, , context]: any[]) => context.handled);
    expect(told).toEqual([undefined, [{ x: 60, y: H - 30, w: 80, h: 50 }], [{ x: 60, y: -30, w: 80, h: 50 }]]);

    const [upper, lower] = vi.mocked(encodeCanvasFast).mock.calls.map(([canvas]) => canvas);
    expect([upper.width, upper.height, lower.height]).toEqual([W, H, H]);
    const red = [255, 0, 0], paper = [255, 255, 255];
    expect([pixel(upper, 100, H - 31), pixel(upper, 100, H - 30), pixel(upper, 100, H - 1)]).toEqual([paper, red, red]);
    expect([pixel(lower, 100, 0), pixel(lower, 100, 19), pixel(lower, 100, 20)]).toEqual([red, red, paper]);
    expect([pixel(upper, 100, 110), pixel(lower, 100, 110)]).toEqual([red, red]); // their own texts
    expect(pixel(upper, 42, H - 1)).toEqual([0, 0, 0]); // the balloon stays
  });

  it('stays as drawn in both of them when the other picture does not arrive', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const pipeline = orchestrator();
    await pipeline.runPipeline(1, undefined, false, { url: 'a', below: 'b' });
    beside.set('2:above', new Blob(['upper']));
    await pipeline.runPipeline(2, undefined, false, { url: 'b', above: 'a' });
    expect(translate.mock.calls.map(([texts]) => texts)).toEqual([['own'], ['own']]);
    warn.mockRestore();
  });

  it('is not looked for where the picture ends in blank paper', async () => {
    const pipeline = orchestrator();
    await pipeline.runPipeline(1, undefined, false, { url: 'a', above: 'z' });
    const asked = vi.mocked((globalThis as any).chrome.runtime.sendMessage).mock.calls.map(([message]: any[]) => message.type);
    expect(asked).not.toContain('GET_NEIGHBOUR_PAGE');
    expect(read).toHaveBeenCalledTimes(1);
  });
});
