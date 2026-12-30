import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

/** Pictures the patched drawImage handed to the real one. */
let drawn: unknown[];
let answers: Record<'anonymous' | 'again', boolean>;
const realDraw = function (picture: unknown) { drawn.push(picture); };
class Context { drawImage(_picture: unknown, ..._rest: unknown[]) {} save() {} restore() {} setTransform() {} getTransform() { return null; } }

beforeEach(async () => {
  vi.resetModules();
  drawn = [];
  Context.prototype.drawImage = realDraw;
  delete (window as any).__lat_untaint_active__;
  vi.stubGlobal('CanvasRenderingContext2D', Context);
  URL.createObjectURL = vi.fn(() => 'blob:https://reader.example/again');
  URL.revokeObjectURL = vi.fn();
  vi.stubGlobal('fetch', vi.fn(async () => { if (!answers.again) throw new TypeError('Failed to fetch'); return { ok: true, blob: async () => new Blob(['x']) }; }));
  HTMLImageElement.prototype.decode = async () => {};
  // jsdom loads no pictures: the copy asked for with permission answers as the test says.
  vi.spyOn(HTMLImageElement.prototype, 'src', 'set').mockImplementation(function (this: HTMLImageElement, url: string) {
    this.setAttribute('src', url);
    if (this.crossOrigin === 'anonymous') setTimeout(() => this.dispatchEvent(new Event(answers.anonymous ? 'load' : 'error')));
  });
  vi.spyOn(HTMLImageElement.prototype, 'complete', 'get').mockReturnValue(false);
  await import('./untaint');
});
afterEach(() => { vi.restoreAllMocks(); vi.unstubAllGlobals(); });

const draw = async (size = [800, 1200]) => {
  const picture = document.createElement('img');
  picture.setAttribute('src', 'https://cdn.example/page.jpg');
  Object.defineProperties(picture, { naturalWidth: { value: size[0] }, naturalHeight: { value: size[1] } });
  (CanvasRenderingContext2D.prototype.drawImage as any).call(new Context(), picture, 0, 0);
  await new Promise((r) => setTimeout(r, 20));
  return picture;
};

describe('keeping canvases readable', () => {
  it('draws the copy that was loaded with permission', async () => {
    answers = { anonymous: true, again: false };
    const picture = await draw();
    expect(fetch).not.toHaveBeenCalled();
    expect(drawn.at(-1)).not.toBe(picture);
    expect((drawn.at(-1) as HTMLImageElement).crossOrigin).toBe('anonymous');
  });

  it('asks the server again when the browser only has a copy without permission', async () => {
    answers = { anonymous: false, again: true };
    const picture = await draw();
    expect(fetch).toHaveBeenCalledWith('https://cdn.example/page.jpg', expect.objectContaining({ cache: 'reload', mode: 'cors' }));
    expect(drawn.at(-1)).not.toBe(picture);
    expect((drawn.at(-1) as HTMLImageElement).getAttribute('src')).toBe('blob:https://reader.example/again');
  });

  it('does not download icons again', async () => {
    answers = { anonymous: false, again: true };
    const icon = await draw([64, 64]);
    expect(fetch).not.toHaveBeenCalled();
    expect(drawn.at(-1)).toBe(icon);
  });

  it('draws the picture itself when no permission is to be had', async () => {
    answers = { anonymous: false, again: false };
    expect(drawn.at(-1)).toBeUndefined();
    const picture = await draw();
    expect(drawn.at(-1)).toBe(picture);
  });
});
