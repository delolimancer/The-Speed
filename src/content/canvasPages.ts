/**
 * Readers that draw their pages on a <canvas> (Shonen Jump+ and others). A canvas has no address, says nothing when it is
 * drawn on, and may show another page a moment later. Here every page drawn on one gets a short address of its own, and the
 * finished translation is drawn on the same canvas.
 */

/** Smaller canvases are charts, avatars or the site's own drawings; automatic mode leaves them alone. */
const MIN_PAGE_WIDTH = 300;
const MIN_PAGE_HEIGHT = 400;
/** Side of the thumbnail that tells two pages apart without encoding them. */
const SIGNATURE_SIDE = 24;
/** Mean difference of two thumbnails (0-255) below which they are the same page: scaling is not exact to the last bit. */
const SAME_PAGE_DIFFERENCE = 0.5;
const MARKERS = ['data-lat-translated', 'data-lat-applied-src', 'data-lat-job-id', 'data-lat-show-original', 'data-lat-id'];

interface CanvasPage {
  /** Address of the page as the site drew it. */
  url: string;
  /** How the canvas looked when it was last known to show this page or its translation. */
  signature: Uint8ClampedArray;
  /** Picture that was asked for last, so that a slower one does not overwrite it. */
  wanted?: string;
}
const pages = new WeakMap<HTMLCanvasElement, CanvasPage>();
/** The same page on a new canvas (a reader rebuilt after a resize) keeps its address, and with it its translation. */
const addresses = new Map<string, string>();
let thumbnail: CanvasRenderingContext2D | null | undefined;

/** @returns Whether a canvas is large enough to be a page. */
export const isPageCanvas = (element: Element): element is HTMLCanvasElement =>
  element instanceof HTMLCanvasElement && element.width >= MIN_PAGE_WIDTH && element.height >= MIN_PAGE_HEIGHT;

/** @returns Whether the site draws its pages on canvases; its ordinary pictures are then covers, adverts and buttons. */
export const hasCanvasPages = (): boolean => Array.from(document.querySelectorAll('canvas')) // drawn or not yet
  .filter((c) => isPageCanvas(c) && c.getBoundingClientRect().height > 0).length > 1;

/** @returns A thumbnail of the canvas, or null when it cannot be read or everything on it has one color (not drawn yet). */
function signatureOf(canvas: HTMLCanvasElement): Uint8ClampedArray | null {
  if (thumbnail === undefined) {
    const small = document.createElement('canvas');
    small.width = small.height = SIGNATURE_SIDE;
    thumbnail = small.getContext('2d', { willReadFrequently: true });
    // Averages whole areas: a few small words on an otherwise white page must leave a trace.
    if (thumbnail) thumbnail.imageSmoothingQuality = 'high';
  }
  if (!thumbnail) return null;
  try {
    thumbnail.clearRect(0, 0, SIGNATURE_SIDE, SIGNATURE_SIDE);
    thumbnail.drawImage(canvas, 0, 0, SIGNATURE_SIDE, SIGNATURE_SIDE);
    const { data } = thumbnail.getImageData(0, 0, SIGNATURE_SIDE, SIGNATURE_SIDE);
    for (let i = 4; i < data.length; i++) if (data[i] !== data[i % 4]) return data;
  } catch {
    // Drawn from another site without permission to read it.
  }
  return null;
}

function looksSame(a: Uint8ClampedArray, b: Uint8ClampedArray): boolean {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += Math.abs(a[i] - b[i]);
  return sum / a.length < SAME_PAGE_DIFFERENCE;
}

/** FNV-1a; tells apart the few hundred pages of a tab. */
function fingerprint(text: string): string {
  let hash = 0x811c9dc5;
  for (let i = 0; i < text.length; i++) hash = Math.imul(hash ^ text.charCodeAt(i), 0x01000193);
  return `${text.length}:${hash >>> 0}`;
}

function addressOf(dataUrl: string): string {
  const key = fingerprint(dataUrl);
  let url = addresses.get(key);
  if (!url) {
    const bytes = Uint8Array.from(atob(dataUrl.slice(dataUrl.indexOf(',') + 1)), (c) => c.charCodeAt(0));
    url = URL.createObjectURL(new Blob([bytes], { type: 'image/png' }));
    addresses.set(key, url);
  }
  return url;
}

/**
 * @param canvas - A page-sized canvas.
 * @returns Whether it shows something else than when it was last looked at: drawn at last, or another page.
 */
export function hasNewPage(canvas: HTMLCanvasElement): boolean {
  const known = pages.get(canvas);
  if (known) {
    // Reading a canvas back costs a few milliseconds; the ones out of sight can wait.
    const { left, right, top, bottom } = canvas.getBoundingClientRect();
    if (right <= 0 || bottom <= 0 || left >= window.innerWidth || top >= window.innerHeight) return false;
  }
  const now = signatureOf(canvas);
  return now !== null && (!known || !looksSame(known.signature, now));
}

/**
 * @param canvas - A page-sized canvas.
 * @returns The address of the untranslated page on it, also while its translation is shown; empty while nothing is drawn or
 * when it cannot be read.
 */
export function canvasPageUrl(canvas: HTMLCanvasElement): string {
  const signature = signatureOf(canvas);
  if (!signature) return '';
  const known = pages.get(canvas);
  if (known && looksSame(known.signature, signature)) return known.url;
  if (known) for (const marker of MARKERS) canvas.removeAttribute(marker);
  try {
    const url = addressOf(canvas.toDataURL('image/png'));
    pages.set(canvas, { url, signature });
    return url;
  } catch {
    return '';
  }
}

/**
 * Draws a picture over the whole canvas: the translation, or the original again.
 *
 * @param canvas - Canvas that showed the page when it was sent.
 * @param pageUrl - Address of that page; nothing is drawn when the reader has turned to another one meanwhile.
 * @param pictureUrl - Picture to show.
 * @returns Whether it was drawn.
 */
export async function drawOnCanvas(canvas: HTMLCanvasElement, pageUrl: string, pictureUrl: string): Promise<boolean> {
  const page = pages.get(canvas);
  if (!page || page.url !== pageUrl) return false;
  page.wanted = pictureUrl;
  const picture = new Image();
  picture.src = pictureUrl;
  try {
    await picture.decode();
  } catch {
    return false;
  }
  if (pages.get(canvas) !== page || page.wanted !== pictureUrl || hasNewPage(canvas)) return false;
  const context = canvas.getContext('2d');
  if (!context) return false;
  context.save();
  context.setTransform(1, 0, 0, 1, 0, 0);
  context.globalAlpha = 1;
  context.globalCompositeOperation = 'source-over';
  context.filter = 'none';
  context.drawImage(picture, 0, 0, canvas.width, canvas.height);
  context.restore();
  page.signature = signatureOf(canvas) ?? page.signature;
  return true;
}
