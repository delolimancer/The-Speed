/**
 * nhentai.net: its addresses. A gallery (/g/<id>/) shows small previews, its reader (/g/<id>/<page>/) one page at a time,
 * and every picture is served by several numbered hosts (i1, i2, … for pages; t1, t2, … for previews).
 */

/** Pages after the one being read that automatic mode translates in advance there. */
export const GALLERY_AHEAD_PAGES = 5;

/** Hosts tried for a page; also the ones used when the site does not say which it has. */
export const GALLERY_IMAGE_SERVERS = [1, 2, 3, 4].map((n) => `https://i${n}.nhentai.net`);

const PAGE_PICTURE = /^https:\/\/i\d*\.nhentai\.net\//;
const PREVIEW_PICTURE = /^https:\/\/t\d*\.nhentai\.net\//;

/** @returns Whether this is a full page of a gallery. */
export const isGalleryPicture = (url: string | undefined): boolean => PAGE_PICTURE.test(url ?? '');

/** @returns Whether this is one of the small previews (gallery overview, search results, covers). */
export const isGalleryPreview = (url: string | undefined): boolean => PREVIEW_PICTURE.test(url ?? '');

/** @returns What identifies the picture: the address itself, without the number of the host for gallery pages. */
export const pictureKey = (url: string): string => url.replace(PAGE_PICTURE, 'https://i.nhentai.net/');

/** @returns Whether two addresses are the same picture. */
export const samePicture = (a: string | undefined, b: string | undefined): boolean =>
  a === b || (a !== undefined && b !== undefined && pictureKey(a) === pictureKey(b));

/** @returns The same gallery page on the other hosts; none for any other address. */
export function otherServers(url: string): string[] {
  if (!isGalleryPicture(url)) return [];
  return GALLERY_IMAGE_SERVERS.map((server) => url.replace(PAGE_PICTURE, `${server}/`)).filter((other) => other !== url);
}

/** @returns The gallery and the page (0: the overview) an address shows, or null when it is not one. */
export function galleryAddress(href: string): { id: string; page: number } | null {
  const m = /^https:\/\/(?:www\.)?nhentai\.net\/g\/(\d+)(?:\/(\d+))?\/?(?:[?#]|$)/.exec(href);
  return m ? { id: m[1], page: Number(m[2] ?? 0) } : null;
}

/** A set of picture addresses in which the hosts of one gallery page count as one. */
export class PictureSet extends Set<string> {
  has(url: string): boolean { return super.has(pictureKey(url)); }
  add(url: string): this { return super.add(pictureKey(url)); }
  delete(url: string): boolean { return super.delete(pictureKey(url)); }
}
