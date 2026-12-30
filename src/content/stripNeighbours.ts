import { resolveImageSource } from './mediaTargets';

/**
 * Finds the pictures that directly go on above and below a picture of a strip.
 *
 * Whether they really belong together is decided from their pixels (offscreen/services/pageSeams.ts); here only their
 * place on the page counts. Both pictures get their half of a speech on the cut from one result, so both must be asked
 * for with each other: a picture that was translated without the other one keeps its half as drawn, and so must that one.
 */
export interface Neighbours { above?: string; below?: string }

/** Room between two pictures of one strip, in CSS pixels: a line of text below an inline picture leaves a few. */
const MAX_GAP_PX = 8;
const MAX_SHIFT_PX = 2;
/** Icons and buttons between two pages that are passed over. */
const MAX_LOOK = 4;

/** What each picture was asked for with, for as long as the page is open. */
const askedWith = new Map<string, Neighbours>();

function beside(img: HTMLImageElement, step: 1 | -1): HTMLImageElement | null {
  const all = Array.from((img.getRootNode() as ParentNode).querySelectorAll('img'));
  const own = img.getBoundingClientRect();
  for (let i = all.indexOf(img) + step, looked = 0; i >= 0 && i < all.length && looked < MAX_LOOK; i += step, looked++) {
    const other = all[i];
    if (other.closest('[id^="lat"], [class^="lat"]')) continue;
    const rect = other.getBoundingClientRect();
    // A picture that has not been loaded has no size of its own yet, but it has its place.
    const isLoaded = other.naturalWidth > 2;
    if (isLoaded && rect.width < own.width / 2) continue;
    const gap = step > 0 ? rect.top - own.bottom : own.top - rect.bottom;
    if (Math.abs(gap) > MAX_GAP_PX) return null;
    const isAligned = Math.abs(rect.left - own.left) <= MAX_SHIFT_PX && Math.abs(rect.width - own.width) <= MAX_SHIFT_PX;
    return isLoaded && !isAligned ? null : other;
  }
  return null;
}

/**
 * @param img - The picture being asked for, or null when the page is not shown in one.
 * @param url - Its address.
 * @param othersFollow - Whether its neighbours will be translated without being asked for (automatic mode, whole chapter).
 * @param isFinished - Whether a picture has a translation already.
 * @returns The neighbours to ask for it with.
 */
export function askWithNeighbours(img: Element | null | undefined, url: string, othersFollow: boolean, isFinished: (url: string) => boolean): Neighbours {
  const found: Neighbours = {};
  if (img instanceof HTMLImageElement && img.isConnected) {
    for (const [side, opposite, step] of [['above', 'below', -1], ['below', 'above', 1]] as const) {
      const other = beside(img, step);
      const address = other ? resolveImageSource(other) : '';
      if (!address || address === url || address.startsWith('data:')) continue;
      const record = askedWith.get(address);
      if (record ? record[opposite] === url : othersFollow && !isFinished(address)) found[side] = address;
    }
  }
  askedWith.set(url, found);
  return found;
}

/** What a request for a picture says about its neighbours: nothing when it has none. */
export const inStrip = (neighbours: Neighbours): { strip?: Neighbours } => (neighbours.above || neighbours.below ? { strip: neighbours } : {});

/** For tests: forgets every request. */
export const forgetRequests = (): void => askedWith.clear();
