// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { knownCopy, originalCopy } from './originals';
import { toggleImageDisplay } from './imageReplacer';

const DATA = 'data:image/png;base64,iVBORw0KGgo=';
let made = 0;
const tick = () => new Promise((r) => setTimeout(r, 0));

beforeEach(() => {
  document.body.innerHTML = '';
  URL.createObjectURL = vi.fn(() => `blob:copy-${++made}`);
  // The site has taken every blob: address back.
  vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('Failed to fetch')));
  vi.stubGlobal('chrome', { runtime: { sendMessage: vi.fn(async (m: any) => (m.payload.url.endsWith('gone') ? { status: 'error' } : { status: 'success', dataUrl: DATA })) } });
});
afterEach(() => { vi.unstubAllGlobals(); });

describe('originals whose address no longer opens', () => {
  it('asks for the picture once and keeps the copy', async () => {
    const url = 'blob:https://reader.example/one';
    const [a, b] = await Promise.all([originalCopy(url), originalCopy(url)]);
    expect(a).toBe(b);
    expect(await originalCopy(url)).toBe(a);
    expect(knownCopy(url)).toBe(a);
    expect(chrome.runtime.sendMessage).toHaveBeenCalledTimes(1);
    expect(chrome.runtime.sendMessage).toHaveBeenCalledWith({ type: 'GET_ORIGINAL_IMAGE', payload: { url } });
  });

  it('gives up quietly when the picture is gone, and leaves ordinary addresses to the browser', async () => {
    expect(await originalCopy('blob:https://reader.example/gone')).toBeNull();
    expect(await originalCopy('https://reader.example/1.jpg')).toBeNull();
    expect(chrome.runtime.sendMessage).toHaveBeenCalledTimes(1);
  });

  it('shows the copy on the page, unless the reader went back to the translation meanwhile', async () => {
    const picture = (id: string) => {
      const img = document.createElement('img');
      img.setAttribute('data-lat-orig-src', `blob:https://reader.example/${id}`); img.setAttribute('data-lat-applied-src', 'blob:vi'); img.src = 'blob:vi';
      document.body.appendChild(img);
      return { imgElement: img, sourceElement: img, surfaceElement: img, kind: 'image', srcUrl: `blob:https://reader.example/${id}` } as any;
    };
    const a = picture('two');
    toggleImageDisplay(a, true); a.imgElement.dispatchEvent(new Event('error')); await tick(); await tick();
    expect(a.imgElement.src).toBe(knownCopy('blob:https://reader.example/two'));
    toggleImageDisplay(a, false);
    expect(a.imgElement.src).toBe('blob:vi');
    toggleImageDisplay(a, true);
    expect(a.imgElement.src).toBe(knownCopy('blob:https://reader.example/two'));

    const b = picture('three');
    toggleImageDisplay(b, true); b.imgElement.dispatchEvent(new Event('error')); toggleImageDisplay(b, false); await tick(); await tick();
    expect(b.imgElement.src).toBe('blob:vi');
  });
});
