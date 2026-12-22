import { describe, expect, it } from 'vitest';
import { readParts } from './nativeEngine';

const part = (head: unknown, blob = new Uint8Array()): Uint8Array => {
  const json = new TextEncoder().encode(JSON.stringify(head));
  const out = new Uint8Array(8 + json.length + blob.length);
  new DataView(out.buffer).setUint32(0, json.length, true);
  new DataView(out.buffer).setUint32(4, blob.length, true);
  out.set(json, 8);
  out.set(blob, 8 + json.length);
  return out;
};

/** The same bytes, cut into pieces of `size`, as a network would. */
const stream = (bytes: Uint8Array, size: number) => new ReadableStream<Uint8Array>({
  start(controller) {
    for (let i = 0; i < bytes.length; i += size) controller.enqueue(bytes.slice(i, i + size));
    controller.close();
  },
});

describe('readParts', () => {
  const layout = part({ page: 7, layout: { dets: [] } }, new Uint8Array([1, 2, 3, 4]));
  const text = part({ page: 7, ocr: { lines: [{ text: 'YOU\u2019LL — こんにちは' }] } });
  const bytes = new Uint8Array([...layout, ...text]);

  it.each([1, 5, 13, 10_000])('reads both parts whatever the pieces (%i bytes)', async (size) => {
    const seen = [];
    for await (const { head, blob } of readParts(stream(bytes, size))) seen.push({ head, blob: [...new Uint8Array(blob)] });
    expect(seen).toEqual([
      { head: { page: 7, layout: { dets: [] } }, blob: [1, 2, 3, 4] },
      { head: { page: 7, ocr: { lines: [{ text: 'YOU\u2019LL — こんにちは' }] } }, blob: [] },
    ]);
  });

  it('reports an answer that breaks off', async () => {
    const read = async () => { for await (const _ of readParts(stream(bytes.slice(0, -3), 9))); };
    await expect(read()).rejects.toThrow('in the middle of an answer');
  });
});
