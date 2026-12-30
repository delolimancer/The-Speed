import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { GoogleTranslateEngine } from './GoogleTranslateEngine';

describe('GoogleTranslateEngine', () => {
  let engine: GoogleTranslateEngine;
  let originalFetch: typeof global.fetch;

  beforeEach(() => {
    engine = new GoogleTranslateEngine();
    originalFetch = global.fetch;
    vi.clearAllMocks();
  });

  afterEach(() => {
    global.fetch = originalFetch;
    vi.restoreAllMocks();
  });

  it('initializes cleanly without errors', async () => {
    await expect(engine.init()).resolves.toBeUndefined();
  });

  it('returns an empty array when empty or invalid input is provided', async () => {
    await engine.init();
    await expect(engine.translate([])).resolves.toEqual([]);
    await expect(engine.translate(null as any)).resolves.toEqual([]);
  });

  it('translates a single text string directly without delimiter tags', async () => {
    await engine.init();

    const mockResponse = [[['Hello', 'こんにちは', null, null, 10]]];
    global.fetch = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => mockResponse,
    } as Response);

    const result = await engine.translate(['こんにちは'], 'ja', 'en');

    expect(result).toEqual(['Hello']);
    expect(global.fetch).toHaveBeenCalledTimes(1);

    const calledUrl = (global.fetch as any).mock.calls[0][0];
    expect(calledUrl).toContain('https://translate.googleapis.com/translate_a/single');
    expect(calledUrl).toContain('q=%E3%81%93%E3%82%93%E3%81%AB%E3%81%A1%E3%81%AF');
  });

  it('asks once more for a line that came back as it was, by itself', async () => {
    const answers: Record<string, string> = { '\u9152\u304f\u3055 !!': 'Smells of sake!!', '\u3079\u3064\u306b': '\u3079\u3064\u306b' };
    global.fetch = vi.fn().mockImplementation(async (url: string) => {
      const asked = new URL(url).searchParams.get('q')!;
      const answer = answers[asked] ?? 'Hello\n\n\u27e61\u27e7\n\n\u9152\u304f\u3055 !!\n\n\u27e62\u27e7\n\n\u3079\u3064\u306b\n\n\u27e63\u27e7\n\nNaruto';
      return { ok: true, json: async () => [[[answer, '', null, null, 10]]] } as Response;
    });
    const result = await engine.translate(['\u3053\u3093\u306b\u3061\u306f', '\u9152\u304f\u3055 !!', '\u3079\u3064\u306b', 'Naruto'], 'auto', 'en');
    expect(result).toEqual(['Hello', 'Smells of sake!!', '\u3079\u3064\u306b', 'Naruto']);
    expect(global.fetch).toHaveBeenCalledTimes(3); // the page, and the two Japanese lines; a name in Latin letters is no question
  });

  it('does not ask again after a failure, when nothing was answered', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {});
    global.fetch = vi.fn().mockResolvedValue({ ok: false, status: 503, statusText: 'Service Unavailable' } as Response);
    expect(await engine.translate(['\u3053\u3093\u306b\u3061\u306f', '\u3079\u3064\u306b'], 'auto', 'en')).toEqual(['\u3053\u3093\u306b\u3061\u306f', '\u3079\u3064\u306b']);
    expect(global.fetch).toHaveBeenCalledTimes(2); // one request, tried with both clients
  });

  it('rests when Google has had enough, with everything else it wants to ask, and then asks once more', async () => {
    vi.useFakeTimers();
    vi.spyOn(console, 'warn').mockImplementation(() => {});
    try {
      let isRefusing = true;
      global.fetch = vi.fn().mockImplementation(async () => (isRefusing
        ? { ok: false, status: 429, statusText: 'Too Many Requests' }
        : { ok: true, json: async () => [[['Hello', '', null, null, 10]]] }) as unknown as Response);
      const refused = engine.translate(['\u3053\u3093\u306b\u3061\u306f'], 'auto', 'en');
      await vi.advanceTimersByTimeAsync(10);
      expect(global.fetch).toHaveBeenCalledTimes(2); // with both clients
      const next = engine.translate(['\u3079\u3064\u306b'], 'auto', 'en'); // the page after it
      await vi.advanceTimersByTimeAsync(1000);
      expect(global.fetch).toHaveBeenCalledTimes(2);
      isRefusing = false;
      await vi.advanceTimersByTimeAsync(1000);
      expect(await Promise.all([refused, next])).toEqual([['Hello'], ['Hello']]);
      expect(global.fetch).toHaveBeenCalledTimes(4);
    } finally {
      vi.useRealTimers();
    }
  });

  it('batches multiple text blocks into a single combined request using delimiters', async () => {
    await engine.init();

    const inputTexts = ['こんにちは', 'これはテストです', 'さようなら'];
    // Mock response combining translated texts separated by delimiters
    const mockTranslatedCombined = 'Hello\n\n⟦1⟧\n\nThis is a test\n\n⟦2⟧\n\nGoodbye';
    const mockResponse = [[[mockTranslatedCombined, '', null, null, 10]]];

    global.fetch = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => mockResponse,
    } as Response);

    const results = await engine.translate(inputTexts, 'ja', 'en');

    expect(results).toEqual(['Hello', 'This is a test', 'Goodbye']);
    // Verified: Only 1 fetch request was sent for 3 text blocks!
    expect(global.fetch).toHaveBeenCalledTimes(1);

    const calledUrl = (global.fetch as any).mock.calls[0][0];
    expect(decodeURIComponent(calledUrl)).toContain('⟦1⟧');
  });

  it('falls back defensively to individual translations if delimiter matching fails', async () => {
    await engine.init();

    const inputTexts = ['Text 1', 'Text 2'];
    // Malformed response where delimiters were stripped/corrupted
    const malformedResponse = [[['Merged Text Without Delimiters', '', null, null, 1]]];
    const fallbackResponse1 = [[['Translated Text 1', '', null, null, 1]]];
    const fallbackResponse2 = [[['Translated Text 2', '', null, null, 1]]];

    global.fetch = vi.fn()
      .mockResolvedValueOnce({ ok: true, json: async () => malformedResponse } as Response)
      .mockResolvedValueOnce({ ok: true, json: async () => fallbackResponse1 } as Response)
      .mockResolvedValueOnce({ ok: true, json: async () => fallbackResponse2 } as Response);

    const results = await engine.translate(inputTexts, 'en', 'es');

    expect(results).toEqual(['Translated Text 1', 'Translated Text 2']);
    // 1 batch request + 2 fallback individual requests
    expect(global.fetch).toHaveBeenCalledTimes(3);
  });

  it('returns original texts gracefully if network request fails', async () => {
    await engine.init();

    global.fetch = vi.fn().mockRejectedValue(new Error('Network offline / HTTP 429'));

    const inputTexts = ['こんにちは', 'さようなら'];
    const results = await engine.translate(inputTexts, 'ja', 'en');

    // Should fail gracefully and return original inputs without throwing
    expect(results).toEqual(['こんにちは', 'さようなら']);
  });

  it('returns original single text gracefully if single network request fails', async () => {
    await engine.init();

    global.fetch = vi.fn().mockRejectedValue(new Error('Network offline / HTTP 429'));

    const results = await engine.translate(['こんにちは'], 'ja', 'en');

    expect(results).toEqual(['こんにちは']);
  });

  it('aborts stalled client attempts before returning the original text', async () => {
    vi.useFakeTimers();
    global.fetch = vi.fn((_url, options) => new Promise((_resolve, reject) => {
      options?.signal?.addEventListener('abort', () => reject(new DOMException('Aborted', 'AbortError')));
    })) as typeof fetch;

    const translation = engine.translate(['こんにちは'], 'ja', 'en');
    await vi.advanceTimersByTimeAsync(16_000);

    await expect(translation).resolves.toEqual(['こんにちは']);
    expect(global.fetch).toHaveBeenCalledTimes(2);
    vi.useRealTimers();
  });
});
