// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest';
import fs from 'fs';
import path from 'path';
import { CONTROL_INSET_PX, CONTROL_SLOT_PX } from './overlayPlacement';
import {
  createMediaTarget,
  discoverMediaTargets,
  resolveHoverMediaTarget,
  resolveImageSource,
  surfaceContainsPoint,
} from './mediaTargets';

const CONTENT_CSS_PATH = path.resolve(__dirname, 'content.css');
const LARGE_RECT = { x: 50, y: 50, top: 50, left: 50, right: 850, bottom: 1250, width: 800, height: 1200, toJSON: () => ({}) };

/**
 * Assigns a deterministic rendered rectangle to a jsdom element.
 *
 * @param element - Element receiving mocked geometry.
 * @param rect - Rectangle returned by getBoundingClientRect.
 */
function mockRect(element: Element, rect: typeof LARGE_RECT): void {
  vi.spyOn(element, 'getBoundingClientRect').mockReturnValue(rect as DOMRect);
}

/**
 * Creates a synthetic mouse event with controlled client coordinates and event target.
 *
 * @param target - Element receiving the hover event.
 * @param clientX - X viewport coordinate.
 * @param clientY - Y viewport coordinate.
 * @returns Synthetic MouseEvent.
 */
function createMouseEvent(target: Element, clientX: number, clientY: number): MouseEvent {
  const event = new MouseEvent('mouseover', { clientX, clientY, bubbles: true });
  Object.defineProperty(event, 'target', { value: target });
  vi.spyOn(event, 'composedPath').mockReturnValue([target, target.parentElement || document.body, document.body, document]);
  return event;
}

describe('Frontend UI & Button CSS Contract', () => {
  beforeEach(() => {
    document.body.innerHTML = '';
    document.head.innerHTML = '';
  });

  it('keeps the tab on a picture placed by its measured position, inside the slot reserved for it', () => {
    const styleEl = document.createElement('style');
    styleEl.textContent = fs.readFileSync(CONTENT_CSS_PATH, 'utf-8');
    document.head.appendChild(styleEl);
    document.body.innerHTML = '<div id="lat-global-overlay"><div class="lat-translate-control" data-lat-translate-control="true"><button data-lat-translate-button="true">Translate</button></div></div>';
    const wrapper = window.getComputedStyle(document.querySelector('.lat-translate-control')!);
    // Fixed, from the corner of the window: placeControl() writes a translate() in window coordinates.
    expect([wrapper.position, wrapper.left, wrapper.top]).toEqual(['fixed', '0px', '0px']);
    expect(Number(wrapper.zIndex)).toBeGreaterThanOrEqual(999999);
    expect(parseFloat(wrapper.height)).toBeLessThanOrEqual(CONTROL_SLOT_PX - 2 * CONTROL_INSET_PX);
  });
});

describe('Manga Reader & Nested Image Hover Handling Logic', () => {
  beforeEach(() => {
    document.body.innerHTML = '';
    Object.defineProperty(document, 'elementsFromPoint', { configurable: true, value: vi.fn(() => []) });
  });

  it('resolves image immediately when hovering directly on an HTMLImageElement', () => {
    const img = document.createElement('img');
    img.src = 'https://i7.nhentai.net/galleries/12345/1.jpg';
    mockRect(img, LARGE_RECT);
    document.body.appendChild(img);

    const event = createMouseEvent(img, 100, 100);
    const target = resolveHoverMediaTarget(event);

    expect(target).not.toBeNull();
    expect(target?.imgElement).toBe(img);
    expect(target?.surfaceElement).toBe(img);
    expect(target?.srcUrl).toBe('https://i7.nhentai.net/galleries/12345/1.jpg');
    expect(target?.hiddenBacking).toBe(false);
  });

  it('resolves image when cursor hovers over enclosing anchor/div wrapper (e.g. nhentai reader links)', () => {
    const container = document.createElement('div');
    container.id = 'image-container';

    const link = document.createElement('a');
    link.href = '/g/12345/2/';

    const img = document.createElement('img');
    img.src = 'https://i7.nhentai.net/galleries/12345/1.jpg';

    mockRect(container, LARGE_RECT);
    mockRect(link, LARGE_RECT);
    mockRect(img, LARGE_RECT);

    link.appendChild(img);
    container.appendChild(link);
    document.body.appendChild(container);

    // Cursor lands on the <a> link wrapper instead of the raw <img>
    const event = createMouseEvent(link, 150, 150);
    const target = resolveHoverMediaTarget(event);

    expect(target).not.toBeNull();
    expect(target?.imgElement).toBe(img);
    expect(target?.srcUrl).toBe('https://i7.nhentai.net/galleries/12345/1.jpg');
  });

  it('bypasses 1x1 blank GIF and SVG placeholders to retrieve actual data-src', () => {
    const img = document.createElement('img');
    img.src = 'data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7';
    img.setAttribute('data-src', 'https://i7.nhentai.net/galleries/12345/1.jpg');
    mockRect(img, LARGE_RECT);
    document.body.appendChild(img);

    const resolved = resolveImageSource(img);
    expect(resolved).toBe('https://i7.nhentai.net/galleries/12345/1.jpg');

    const target = createMediaTarget(img);
    expect(target).not.toBeNull();
    expect(target?.srcUrl).toBe('https://i7.nhentai.net/galleries/12345/1.jpg');
  });

  it('tolerates subpixel mouse coordinates within 3px tolerance margin', () => {
    const element = document.createElement('div');
    mockRect(element, { x: 100, y: 100, top: 100, left: 100, right: 300, bottom: 300, width: 200, height: 200, toJSON: () => ({}) });

    // Exactly on edge
    expect(surfaceContainsPoint(element, 100, 100)).toBe(true);
    expect(surfaceContainsPoint(element, 300, 300)).toBe(true);

    // 2px outside edge (subpixel margin)
    expect(surfaceContainsPoint(element, 98, 100)).toBe(true);
    expect(surfaceContainsPoint(element, 302, 300)).toBe(true);

    // 10px outside edge -> must reject
    expect(surfaceContainsPoint(element, 89, 100)).toBe(false);
    expect(surfaceContainsPoint(element, 315, 300)).toBe(false);
  });

  it('discovers all eligible images in document for persistent mode while rejecting thumbnails', () => {
    const normalMangaPage = document.createElement('img');
    normalMangaPage.src = 'https://i7.nhentai.net/galleries/12345/1.jpg';
    mockRect(normalMangaPage, LARGE_RECT);

    const thumbnail = document.createElement('img');
    thumbnail.src = 'https://i7.nhentai.net/galleries/12345/thumb.jpg';
    mockRect(thumbnail, { x: 0, y: 0, top: 0, left: 0, right: 80, bottom: 100, width: 80, height: 100, toJSON: () => ({}) });

    document.body.appendChild(normalMangaPage);
    document.body.appendChild(thumbnail);

    const targets = discoverMediaTargets();
    expect(targets).toHaveLength(1);
    expect(targets[0].srcUrl).toBe('https://i7.nhentai.net/galleries/12345/1.jpg');
  });

  it('cleanses stale lat attributes and detects new image when single-page reader navigates to next page', () => {
    const img = document.createElement('img');
    img.src = 'blob:chrome-extension://1234/translated-blob';
    img.setAttribute('data-lat-translated', 'true');
    img.setAttribute('data-lat-orig-src', 'https://i7.nhentai.net/galleries/12345/4.jpg');
    img.setAttribute('data-lat-applied-src', 'blob:chrome-extension://1234/translated-blob');
    img.setAttribute('data-lat-job-id', '42');
    document.body.appendChild(img);

    // Host site single-page reader (nhentai) navigates to page 5 on the recycled <img> element
    img.src = 'https://i7.nhentai.net/galleries/12345/5.jpg';

    // resolveImageSource should detect that current src is 5.jpg (neither blob nor 4.jpg)
    const newSource = resolveImageSource(img);
    expect(newSource).toBe('https://i7.nhentai.net/galleries/12345/5.jpg');

    // Stale lat attributes should be cleared so the element is recognized as fresh
    expect(img.hasAttribute('data-lat-translated')).toBe(false);
    expect(img.hasAttribute('data-lat-applied-src')).toBe(false);
    expect(img.hasAttribute('data-lat-orig-src')).toBe(false);
    expect(img.hasAttribute('data-lat-job-id')).toBe(false);
  });

  it('verifies content.css defines scoped styles for chapter reader modal and floating pill', () => {
    const css = fs.readFileSync(CONTENT_CSS_PATH, 'utf-8');
    expect(css).toContain('.lat-reader-modal');
    expect(css).toContain('.lat-reader-header');
    expect(css).toContain('.lat-reader-viewport');
    expect(css).toContain('.lat-reader-pill');
  });
});
