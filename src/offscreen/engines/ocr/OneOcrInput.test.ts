import { describe, expect, it } from 'vitest';
import { encodeBmp24, oneOcrReadsFormat } from './OneOcrEngine';

const head = (...bytes: number[]) => new Uint8Array([...bytes, 0, 0, 0, 0, 0, 0, 0, 0].slice(0, 8));
const ascii = (s: string) => [...s].map((c) => c.charCodeAt(0));

describe('OneOCR page input', () => {
  it('passes PNG, JPEG, GIF and BMP to OneOCR as they are', () => {
    expect(oneOcrReadsFormat(head(0x89, ...ascii('PNG')))).toBe(true);
    expect(oneOcrReadsFormat(head(0xff, 0xd8, 0xff, 0xe0))).toBe(true);
    expect(oneOcrReadsFormat(head(...ascii('GIF89a')))).toBe(true);
    expect(oneOcrReadsFormat(head(...ascii('BM')))).toBe(true);
  });

  it('sends WebP and AVIF through the browser decoder', () => {
    expect(oneOcrReadsFormat(head(...ascii('RIFF'), 1, 2, 3, 4))).toBe(false);
    expect(oneOcrReadsFormat(head(0, 0, 0, 0x1c, ...ascii('ftyp')))).toBe(false);
    expect(oneOcrReadsFormat(new Uint8Array(0))).toBe(false);
  });

  it('encodes a 24-bit bottom-up BMP with padded rows and no alpha', () => {
    // 3x2 RGBA: row 0 red, green, blue; row 1 white, black, half-transparent grey.
    const data = new Uint8ClampedArray([
      255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255,
      255, 255, 255, 255, 0, 0, 0, 255, 128, 128, 128, 64,
    ]);
    const bmp = new Uint8Array(encodeBmp24({ width: 3, height: 2, data }));
    const view = new DataView(bmp.buffer);
    const stride = 12; // 3 px * 3 bytes = 9, padded to 12
    expect(String.fromCharCode(bmp[0], bmp[1])).toBe('BM');
    expect(view.getUint32(2, true)).toBe(54 + stride * 2);
    expect(view.getInt32(18, true)).toBe(3);
    expect(view.getInt32(22, true)).toBe(2);
    expect(view.getUint16(28, true)).toBe(24);
    // Bottom-up: file row 0 is image row 1, in BGR order.
    expect([...bmp.slice(54, 54 + 9)]).toEqual([255, 255, 255, 0, 0, 0, 128, 128, 128]);
    expect([...bmp.slice(54 + stride, 54 + stride + 9)]).toEqual([0, 0, 255, 0, 255, 0, 255, 0, 0]);
  });
});
