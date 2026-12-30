import { beforeEach, describe, expect, it, vi } from 'vitest';
import { PaddleOcrEngine } from './PaddleOcrEngine';

const KOREAN = ['\uc5b4\ub514 \uac00\ub294 \uac70\uc57c?', '\uc57d\uc18d\uc744 \uc78a\uc740 \uac70\uc57c', '\ubc30\uace0\ud504\ub2e4', '\ucc3e\uc558\ub2e4'];
const JAPANESE = ['\u3069\u3053\u3078\u884c\u304f\u306e', '\u4eca\u65e5\u306f\u96e8\u304c\u964d\u308b', '\u5f85\u3063\u3066\u304f\u308c', '\u3042\u308a\u304c\u3068\u3046'];
const quad = (i: number) => [{ x: i, y: 0 }, { x: i + 240, y: 0 }, { x: i + 240, y: 40 }, { x: i, y: 40 }];
const usual = { name: 'usual' }, korean = { name: 'korean' };

/** An engine whose two models know their own scripts, as measured on the real ones. */
function engineFor(page: { lines: string[] }, isAvailable = true) {
  const engine = new PaddleOcrEngine('v6-small') as any;
  engine.isInitialized = true;
  engine.service = { recognitor: usual, options: { recognition: { charactersDictionary: [] } } };
  engine.koreanReader = vi.fn(async () => (isAvailable ? { recognitor: korean, dictionary: [], isKorean: true } : null));
  engine.readLines = vi.fn(async (_canvas: unknown, polygons: { x: number }[][], reader: { isKorean: boolean }) => polygons.map(([{ x }]) => {
    const text = page.lines[x];
    const isRead = /[A-Z]/.test(text) || /[\uac00-\ud7a3]/.test(text) === reader.isKorean;
    return isRead ? { text, confidence: 0.98 } : { text: '', confidence: 0 };
  }));
  const read = async (lines: string[], sourceLang?: string): Promise<string[]> => {
    page.lines = lines;
    engine.sourceLang = sourceLang;
    engine.readLines.mockClear();
    return (await engine.recognizeCropsFromCanvas({}, lines.map((_, i) => quad(i)))).texts;
  };
  /** How many lines each model was given. */
  const work = (): Record<string, number> => {
    const given: Record<string, number> = { usual: 0, korean: 0 };
    for (const [, polygons, reader] of engine.readLines.mock.calls) given[reader.recognitor.name] += polygons.length;
    return given;
  };
  return { engine, read, work };
}

describe('pages in Korean', () => {
  let page: { lines: string[] };
  beforeEach(() => { page = { lines: [] }; vi.spyOn(console, 'log').mockImplementation(() => {}); });

  it('are found without choosing a language, and the next page is read with that model at once', async () => {
    const { read, work } = engineFor(page);
    expect(await read([...KOREAN, 'BANG'])).toEqual([...KOREAN, 'BANG']);
    expect(work()).toEqual({ usual: 5, korean: 5 });
    expect(await read(KOREAN)).toEqual(KOREAN);
    expect(work()).toEqual({ usual: 0, korean: 4 });
  });

  it('do not change how other pages are read', async () => {
    const { engine, read, work } = engineFor(page);
    expect(await read(JAPANESE)).toEqual(JAPANESE);
    expect(work()).toEqual({ usual: 4, korean: 0 });
    expect(engine.koreanReader).not.toHaveBeenCalled();
  });

  it('are still expected after a picture without any text', async () => {
    const { read, work } = engineFor(page);
    await read(KOREAN);
    await read(['']);
    await read(KOREAN);
    expect(work()).toEqual({ usual: 0, korean: 4 });
  });

  it('are left behind when the reader opens another comic', async () => {
    const { read, work } = engineFor(page);
    await read(KOREAN);
    expect(await read(JAPANESE)).toEqual(JAPANESE);
    expect(await read(JAPANESE)).toEqual(JAPANESE);
    expect(work()).toEqual({ usual: 4, korean: 0 });
  });

  it('may hold lines in other scripts', async () => {
    const { read } = engineFor(page);
    const mixed = [KOREAN[0], KOREAN[1], JAPANESE[0], KOREAN[2]];
    expect(await read(mixed)).toEqual(mixed);
    expect(await read(mixed)).toEqual(mixed);
  });

  it('are read with that model when Korean is chosen, never when another language is', async () => {
    const { read, work } = engineFor(page);
    expect(await read(KOREAN, 'ko')).toEqual(KOREAN);
    expect(work()).toEqual({ usual: 0, korean: 4 });
    expect(await read(KOREAN, 'ja')).toEqual(['', '', '', '']);
    expect(work()).toEqual({ usual: 4, korean: 0 });
  });

  it('stay unread, without an error, while the model cannot be loaded', async () => {
    const { read } = engineFor(page, false);
    expect(await read(KOREAN)).toEqual(['', '', '', '']);
  });
});
