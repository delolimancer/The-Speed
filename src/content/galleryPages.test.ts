// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { MAX_INTERACTIVE_QUEUE_CAPACITY, resolveQueueCapacity } from '../background/queueAdmission';
import { GALLERY_AHEAD_PAGES, galleryAddress, isGalleryPicture, isGalleryPreview, otherServers, PictureSet, samePicture } from '../shared/gallery';
import { createChapterTranslationRegistry } from './chapterZip';

const page = (number: number) => ({
  number, path: `galleries/77/${number}.webp`, width: 1280, height: 1800,
  thumbnail: `galleries/77/${number}t.webp`, thumbnail_width: 250, thumbnail_height: 350,
});

describe('gallery addresses', () => {
  it('recognises the overview and the pages of a gallery, and nothing else', () => {
    expect(galleryAddress('https://nhentai.net/g/123/')).toEqual({ id: '123', page: 0 });
    expect(galleryAddress('https://nhentai.net/g/123/7/')).toEqual({ id: '123', page: 7 });
    expect(galleryAddress('https://nhentai.net/')).toBeNull();
    expect(galleryAddress('https://example.com/g/123/7/')).toBeNull();
  });

  it('takes one page on two hosts for the same picture, and leaves other sites alone', () => {
    expect(samePicture('https://i1.nhentai.net/galleries/77/5.webp', 'https://i3.nhentai.net/galleries/77/5.webp')).toBe(true);
    expect(samePicture('https://i1.nhentai.net/galleries/77/5.webp', 'https://i1.nhentai.net/galleries/77/6.webp')).toBe(false);
    expect(samePicture('https://i1.example.com/5.webp', 'https://i3.example.com/5.webp')).toBe(false);
    const queued = new PictureSet().add('https://i1.nhentai.net/galleries/77/5.webp');
    expect(queued.has('https://i4.nhentai.net/galleries/77/5.webp')).toBe(true);
    expect(isGalleryPicture('https://t1.nhentai.net/galleries/77/5t.webp')).toBe(false);
    expect(isGalleryPreview('https://t1.nhentai.net/galleries/77/5t.webp')).toBe(true);
  });

  it('names the other hosts of a gallery page only', () => {
    expect(otherServers('https://i2.nhentai.net/galleries/77/5.webp')).toEqual([1, 3, 4].map((n) => `https://i${n}.nhentai.net/galleries/77/5.webp`));
    expect(otherServers('https://example.com/5.webp')).toEqual([]);
  });

  it('leaves room in the queue for the pages translated in advance', () => {
    // Twice the pages in advance, and the interactive slots on top (the ahead copy has more room everywhere).
    expect(resolveQueueCapacity(1, false, true)).toBeGreaterThanOrEqual(MAX_INTERACTIVE_QUEUE_CAPACITY + 2 * GALLERY_AHEAD_PAGES);
  });
});

describe('the page list of a gallery', () => {
  beforeEach(() => { vi.resetModules(); });
  afterEach(() => { vi.unstubAllGlobals(); });
  const answers = (gallery: unknown, config: unknown) => vi.fn(async (url: string) => {
    const body = url.endsWith('/config') ? config : gallery;
    return body ? { ok: true, json: async () => body } : { ok: false, status: 503 };
  });

  it('gives the full pages in order and what each preview stands for', async () => {
    vi.stubGlobal('fetch', answers({ pages: [page(2), page(1)] }, { image_servers: ['https://i8.nhentai.net', 'https://i9.nhentai.net'] }));
    const { currentGallery, pageOfGalleryPreview } = await import('./galleryPages');
    await new Promise<void>((done) => { expect(currentGallery('https://nhentai.net/g/5/', done)).toBeNull(); });
    const gallery = currentGallery('https://nhentai.net/g/5/2/')!;
    expect(gallery.pages.map(({ url }) => url)).toEqual(['https://i8.nhentai.net/galleries/77/1.webp', 'https://i9.nhentai.net/galleries/77/2.webp']);
    expect(gallery.pages[0]).toMatchObject({ width: 1280, height: 1800 });
    expect(pageOfGalleryPreview('https://t3.nhentai.net/galleries/77/2t.webp')).toBe('https://i9.nhentai.net/galleries/77/2.webp');
    expect(fetch).toHaveBeenCalledTimes(2);
  });

  it('uses the usual hosts when the site does not name them, and asks once when the list fails', async () => {
    vi.stubGlobal('fetch', answers({ pages: [page(1)] }, null));
    let { currentGallery } = await import('./galleryPages');
    await new Promise<void>((done) => { currentGallery('https://nhentai.net/g/5/', done); });
    expect(currentGallery('https://nhentai.net/g/5/')!.pages[0].url).toBe('https://i1.nhentai.net/galleries/77/1.webp');

    vi.resetModules();
    vi.stubGlobal('fetch', answers(null, null));
    vi.spyOn(console, 'warn').mockImplementation(() => undefined);
    ({ currentGallery } = await import('./galleryPages'));
    currentGallery('https://nhentai.net/g/6/');
    await new Promise((done) => setTimeout(done, 5));
    expect(currentGallery('https://nhentai.net/g/6/')).toBeNull();
    expect(fetch).toHaveBeenCalledTimes(2);
    expect(currentGallery('https://example.com/g/6/')).toBeNull();
  });
});

describe('translated pages of galleries', () => {
  const create = (maxSessionBytes?: number) => {
    const revoked: string[] = [];
    const registry = createChapterTranslationRegistry({
      keyOf: (url) => url.replace(/i\d/, 'i'), getSourcePage: () => 'https://nhentai.net/g/5/', maxSessionBytes,
      createTranslatedUrl: (data) => `blob:${data.slice(-4)}`, revokeTranslatedUrl: (url) => { revoked.push(url); },
    });
    const add = (url: string, job: number, data: string) => { registry.remember(url); return registry.complete(url, `data:image/png;base64,${data}`, job); };
    return { registry, revoked, add };
  };

  it('are found whichever host the site uses', () => {
    const { registry, add } = create();
    const record = add('https://i1.nhentai.net/5.webp', 1, 'AAAA');
    expect(record).toBeDefined();
    expect(registry.get('https://i3.nhentai.net/5.webp')).toBe(record);
  });

  it('make room for new ones, the oldest first, except those on the page', () => {
    const { registry, revoked, add } = create(9);
    add('https://i1.nhentai.net/1.webp', 1, 'AAAA');
    add('https://i1.nhentai.net/2.webp', 2, 'BBBB');
    add('https://i1.nhentai.net/3.webp', 3, 'CCCC');
    expect(registry.makeRoom(3, (record) => record.translatedUrl !== 'blob:AAAA')).toBe(true);
    expect(revoked).toEqual(['blob:BBBB']);
    expect(registry.getCurrentSessionBytes()).toBe(6);
    expect(add('https://i1.nhentai.net/4.webp', 4, 'DDDD')).toBeDefined();
    expect(registry.makeRoom(3, () => false)).toBe(false);
  });
});
