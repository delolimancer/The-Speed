import { createSafeBlobUrlFromData } from './imageReplacer';

/**
 * Reads a page image behind a blob: URL as a data URL. When the page already revoked the URL, the
 * decoded <img> still showing it is redrawn instead (a same-origin blob does not taint a canvas).
 */
export async function readPageBlobImage(url: string): Promise<string> {
  let blob: Blob | null = null;
  try {
    const response = await fetch(url);
    if (response.ok) blob = await response.blob();
  } catch {
    blob = null;
  }
  if (!blob) {
    const img = Array.from(document.images).find((i) => (i.currentSrc === url || i.src === url) && i.complete && i.naturalWidth > 0);
    if (!img) throw new Error('the page image is no longer available');
    const canvas = document.createElement('canvas');
    canvas.width = img.naturalWidth;
    canvas.height = img.naturalHeight;
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('no 2D canvas to copy the page image');
    ctx.drawImage(img, 0, 0);
    blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, 'image/png'));
    if (!blob) throw new Error('the page image could not be encoded');
  }
  const image = blob;
  return new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(reader.error ?? new Error('the page image could not be read'));
    reader.readAsDataURL(image);
  });
}

/** Copies made so far, by the address the site used. */
const copies = new Map<string, string>();
const pending = new Map<string, Promise<string | null>>();

/** @param url - Address the site used. @returns The copy of that picture, if one was needed before. */
export function knownCopy(url: string): string | undefined {
  return copies.get(url);
}

/**
 * The untranslated picture of a page whose blob: address no longer opens (MANGA Plus takes it back as soon as the picture
 * is shown): copied from the <img> that still shows it, or, once that one shows the translation, from the finished job.
 *
 * @param url - Address the site used.
 * @returns An address that opens, or null when the picture is gone.
 */
export function originalCopy(url: string): Promise<string | null> {
  if (!url.startsWith('blob:')) return Promise.resolve(null);
  const known = copies.get(url);
  if (known) return Promise.resolve(known);
  let work = pending.get(url);
  if (!work) {
    work = readPageBlobImage(url)
      .catch(async () => (await chrome.runtime.sendMessage({ type: 'GET_ORIGINAL_IMAGE', payload: { url } }))?.dataUrl as string | undefined)
      .then((dataUrl) => {
        if (!dataUrl) return null;
        const copy = createSafeBlobUrlFromData(dataUrl);
        copies.set(url, copy);
        return copy;
      })
      .catch((error) => { console.warn('[Content Script] The original picture could not be copied:', error); return null; })
      .finally(() => pending.delete(url));
    pending.set(url, work);
  }
  return work;
}
