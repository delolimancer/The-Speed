import { GALLERY_IMAGE_SERVERS, galleryAddress, isGalleryPreview } from '../shared/gallery';

export interface GalleryPage {
  number: number;
  /** Address of the full picture. */
  url: string;
  width: number;
  height: number;
}
export interface Gallery {
  id: string;
  pages: GalleryPage[];
}

/** After a failure the page list is not asked for again for this long. */
const RETRY_AFTER_MS = 30_000;
const MAX_KNOWN_GALLERIES = 20;

const known = new Map<string, Gallery>();
const pageOfPreview = new Map<string, string>();
const asked = new Map<string, { at: number; whenKnown: Set<() => void> }>();
let servers: Promise<string[]> | undefined;

const pathOf = (url: string): string => {
  try {
    return new URL(url).pathname;
  } catch {
    return '';
  }
};

async function getJson(path: string): Promise<any> {
  const response = await fetch(new URL(path, window.location.origin).href, { credentials: 'same-origin' });
  if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
  return response.json();
}

function imageServers(): Promise<string[]> {
  servers ??= getJson('/api/v2/config').then((config) => {
    const named = (Array.isArray(config?.image_servers) ? config.image_servers : [])
      .filter((server: unknown) => typeof server === 'string' && /^https:\/\/[\w.-]+$/.test(server));
    return named.length > 0 ? named : GALLERY_IMAGE_SERVERS;
  }).catch(() => GALLERY_IMAGE_SERVERS);
  return servers;
}

async function load(id: string): Promise<Gallery> {
  const [answer, hosts] = await Promise.all([getJson(`/api/v2/galleries/${id}`), imageServers()]);
  const pages: GalleryPage[] = [];
  for (const page of Array.isArray(answer?.pages) ? answer.pages : []) {
    if (typeof page?.path !== 'string' || !Number.isInteger(page.number)) continue;
    const url = `${hosts[(page.number - 1) % hosts.length]}/${page.path.replace(/^\//, '')}`;
    pages.push({ number: page.number, url, width: Number(page.width) || 0, height: Number(page.height) || 0 });
    if (typeof page.thumbnail === 'string') pageOfPreview.set(`/${page.thumbnail.replace(/^\//, '')}`, url);
  }
  if (pages.length === 0) throw new Error(`no pages listed for gallery ${id}`);
  pages.sort((a, b) => a.number - b.number);
  return { id, pages };
}

/**
 * The gallery an address belongs to, with the full pictures of all its pages, as the site's own API lists them.
 *
 * @param href - Address of the tab.
 * @param whenKnown - Called once the list has arrived, when it is not known yet.
 * @returns The gallery, or null while it is not known or when the address is not a gallery.
 */
export function currentGallery(href: string, whenKnown?: () => void): Gallery | null {
  const id = galleryAddress(href)?.id;
  if (!id) return null;
  const gallery = known.get(id);
  if (gallery) return gallery;

  const request = asked.get(id);
  if (request && Date.now() - request.at < RETRY_AFTER_MS) {
    if (whenKnown) request.whenKnown.add(whenKnown);
    return null;
  }
  const waiting = new Set(whenKnown ? [whenKnown] : []);
  asked.set(id, { at: Date.now(), whenKnown: waiting });
  load(id).then((loaded) => {
    known.set(id, loaded);
    if (known.size > MAX_KNOWN_GALLERIES) known.delete(known.keys().next().value!);
    asked.delete(id);
    for (const tell of waiting) tell();
  }).catch((error) => {
    waiting.clear();
    console.warn('[Gallery] The page list could not be read; only what the page shows can be translated:', error);
  });
  return null;
}

/** @returns The full page a small preview stands for, or an empty string when it is not known. */
export function pageOfGalleryPreview(shown: string): string {
  return isGalleryPreview(shown) ? pageOfPreview.get(pathOf(shown)) ?? '' : '';
}
