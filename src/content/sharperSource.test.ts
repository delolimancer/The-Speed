// @vitest-environment jsdom
import { beforeEach, describe, expect, it } from 'vitest';
import { createMediaTarget, findSharperSource, resolveImageSource } from './mediaTargets';
import { replaceImageWithTranslation, sanitizeImageAttributes } from './imageReplacer';
import { scanChapterPages } from './scanner';

/** An image as the browser would show it: loaded from `shown`, `natural` pixels wide, laid out `width` wide. */
function picture(attributes: Record<string, string>, shown: string, natural: number, width = 900): HTMLImageElement {
  const img = document.createElement('img');
  for (const [name, value] of Object.entries(attributes)) img.setAttribute(name, value);
  Object.defineProperty(img, 'currentSrc', { get: () => (img.getAttribute('src')?.startsWith('blob:') ? img.src : new URL(shown, document.baseURI).href) });
  Object.defineProperty(img, 'naturalWidth', { get: () => natural });
  Object.defineProperty(img, 'naturalHeight', { get: () => natural * 1.5 });
  img.getBoundingClientRect = () => ({ x: 0, y: 0, top: 0, left: 0, right: width, bottom: width * 1.5, width, height: width * 1.5, toJSON: () => ({}) });
  document.body.append(img);
  return img;
}
const at = (path: string) => new URL(path, document.baseURI).href;

describe('the sharp version of a page', () => {
  beforeEach(() => { document.body.replaceChildren(); });

  it('is the full picture while a small stand-in is shown', () => {
    const img = picture({ src: 'p1_240.jpg', 'data-src': 'p1.jpg' }, 'p1_240.jpg', 240);
    expect(resolveImageSource(img)).toBe(at('p1.jpg'));
  });

  it('is what is shown when that is large enough, or when nothing better is named', () => {
    expect(findSharperSource(picture({ src: 'a.jpg', 'data-src': 'b.jpg' }, 'a.jpg', 1080))).toBe('');
    expect(findSharperSource(picture({ src: 'a.jpg' }, 'a.jpg', 240))).toBe('');
    expect(findSharperSource(picture({ src: 'a.jpg', 'data-url': '/chapter/5' }, 'a.jpg', 240))).toBe('');
    expect(findSharperSource(picture({ src: 'a.jpg', 'data-src': 'loading.gif' }, 'a.jpg', 240))).toBe('');
  });

  it('is a larger candidate of the srcset, but not an oversized one', () => {
    const set = 'p_480.jpg 480w, p_1080.jpg 1080w';
    expect(findSharperSource(picture({ src: 'p_480.jpg', srcset: set }, 'p_480.jpg', 480))).toBe(at('p_1080.jpg'));
    expect(findSharperSource(picture({ src: 'p_480.jpg', srcset: `${set}, p_1800.jpg 1800w, p_4000.jpg 4000w` }, 'p_480.jpg', 480))).toBe(at('p_1800.jpg'));
    expect(findSharperSource(picture({ src: 'p_480.jpg', srcset: set }, 'p_1080.jpg', 480))).toBe('');
    expect(findSharperSource(picture({ src: 'p.jpg', srcset: 'p.jpg, p2.jpg 2x' }, 'p.jpg', 700))).toBe(at('p2.jpg'));
  });

  it('keeps the same address before and after the translation is put in, also when the loader comes later', () => {
    const img = picture({ src: 'p1_240.jpg', 'data-src': 'p1.jpg' }, 'p1_240.jpg', 240);
    sanitizeImageAttributes(img);
    expect(resolveImageSource(img)).toBe(at('p1.jpg'));
    img.setAttribute('data-lat-applied-src', 'blob:translated');
    img.src = 'blob:translated';
    expect(resolveImageSource(img)).toBe(at('p1.jpg'));
  });

  it('keeps pages shown as stand-ins in the chapter reader', () => {
    for (let i = 0; i < 4; i++) picture({ src: `p${i}.jpg` }, `p${i}.jpg`, 1080);
    picture({ src: 'p4_240.jpg', 'data-src': 'p4.jpg' }, 'p4_240.jpg', 240);
    const pages = scanChapterPages(document);
    expect(pages.map((page) => page.url)).toContain(at('p4.jpg'));
    expect(pages.find((page) => page.url === at('p4.jpg'))?.width).toBe(900);
  });

  it('leaves the pages of the chapter reader to the reader', () => {
    const modal = document.createElement('div');
    modal.className = 'lat-reader-modal';
    document.body.append(modal);
    const [onSite, inReader] = [picture({ src: 'p1.jpg' }, 'p1.jpg', 1080), picture({ src: 'p1.jpg' }, 'p1.jpg', 1080)];
    modal.append(inReader);
    const record = { originalUrl: at('p1.jpg'), translatedUrl: 'blob:translated', jobId: 1 } as any;
    for (const img of [onSite, inReader]) replaceImageWithTranslation(createMediaTarget(img)!, record);
    expect(onSite.src).toBe('blob:translated');
    expect(inReader.src).toBe(at('p1.jpg'));
  });
});
