import type { MediaTarget } from './mediaTargets';

/** Smallest rendered size of a picture that is translated in advance (thumbnails and adverts are not pages). */
const MIN_PAGE_WIDTH_PX = 300;
const MIN_PAGE_HEIGHT_PX = 400;
/** Smallest file dimensions of a page the reader keeps hidden until its turn. */
const MIN_HIDDEN_NATURAL_WIDTH = 600;
const MIN_HIDDEN_NATURAL_HEIGHT = 800;

const isShown = (element: Element): boolean => typeof element.checkVisibility !== 'function'
  || element.checkVisibility({ opacityProperty: true, visibilityProperty: true });

/**
 * Splits the known pictures of a document into those on screen and the pages that follow, in reading order.
 *
 * Reading order is document order: right-to-left readers mirror the layout, not the markup.
 *
 * @param known - Every picture seen so far; detached ones are ignored.
 * @param count - Number of following pages wanted.
 * @param width - Viewport width.
 * @param height - Viewport height.
 * @returns Pictures on screen, then at most `count` pages after the last of them.
 */
export function planPagesAhead<T extends Pick<MediaTarget, 'surfaceElement'>>(
  known: Iterable<T>,
  count: number,
  width = window.innerWidth,
  height = window.innerHeight,
): { visible: T[]; ahead: T[] } {
  const pages = [...known]
    .filter((page) => page.surfaceElement.isConnected)
    .sort((a, b) => (a.surfaceElement.compareDocumentPosition(b.surfaceElement) & Node.DOCUMENT_POSITION_FOLLOWING ? -1 : 1))
    .map((page) => ({ page, rect: page.surfaceElement.getBoundingClientRect(), shown: isShown(page.surfaceElement) }));
  const onScreen = pages.filter(({ rect, shown }) => shown && rect.width > 0
    && rect.bottom > 0 && rect.top < height && rect.right > 0 && rect.left < width);

  let next = onScreen.length > 0
    ? pages.indexOf(onScreen[onScreen.length - 1]) + 1
    : pages.findIndex(({ rect, shown }) => shown && rect.width > 0 && rect.top >= height); // above the first page
  if (next < 0) next = pages.length;

  const isPage = ({ rect, shown }: (typeof pages)[number]): boolean => !shown || rect.width === 0
    || (rect.width >= MIN_PAGE_WIDTH_PX && rect.height >= MIN_PAGE_HEIGHT_PX);
  return {
    visible: onScreen.map(({ page }) => page),
    ahead: pages.slice(next).filter(isPage).slice(0, count).map(({ page }) => page),
  };
}

/** A page that shows less than this at the edge of the screen is not being read. */
const MIN_SHOWN_PX = 5;

/**
 * Puts pages in the order in which they should be ready: on screen, still to come, already passed.
 *
 * Below the screen is ahead and above it is behind. Beside it depends on the direction of the reader, so there the
 * document decides (see planPagesAhead), seen from the picture that fills most of the screen: covers and adverts around the
 * reader are on screen too, at either end of the document. Within a group the nearest page is first.
 *
 * @param pages - Pages to order; detached ones are left out.
 * @param width - Viewport width.
 * @param height - Viewport height.
 * @returns The pages, the most urgent one first.
 */
export function inReadingOrder<T extends Pick<MediaTarget, 'surfaceElement'>>(
  pages: Iterable<T>,
  width = window.innerWidth,
  height = window.innerHeight,
): T[] {
  const follows = (a: Element, b: Element): boolean => (a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING) !== 0;
  const placed = [...pages].filter((page) => page.surfaceElement.isConnected)
    .sort((a, b) => (follows(a.surfaceElement, b.surfaceElement) ? -1 : 1))
    .map((page) => {
      const { left, right, top, bottom } = page.surfaceElement.getBoundingClientRect();
      const beside = Math.max(0, left - width, -right);
      const beyond = Math.max(0, top - height, -bottom);
      const shownWidth = Math.min(right, width) - Math.max(left, 0);
      const shownHeight = Math.min(bottom, height) - Math.max(top, 0);
      const shown = shownWidth >= MIN_SHOWN_PX && shownHeight >= MIN_SHOWN_PX ? shownWidth * shownHeight : 0;
      return { page, top, bottom, shown, distance: beside + beyond };
    });
  const open = placed.reduce<(typeof placed)[number] | undefined>((most, entry) => (entry.shown > (most?.shown ?? 0) ? entry : most), undefined);
  const groupOf = ({ page, top, bottom, shown }: (typeof placed)[number]): number => {
    if (shown > 0) return 0;
    if (top >= height) return 1;
    if (bottom <= 0) return 2;
    return !open || follows(open.page.surfaceElement, page.surfaceElement) ? 1 : 2;
  };
  return placed.map((entry) => ({ ...entry, group: groupOf(entry) }))
    .sort((a, b) => a.group - b.group || (a.group === 0 ? 0 : a.distance - b.distance))
    .map(({ page }) => page);
}

/**
 * Describes a downloaded page that the reader keeps hidden (page-flip readers preload the next pages that way).
 *
 * @param img - Picture that has finished loading and is not displayed.
 * @returns A target for it, or null when it is displayed or too small to be a page.
 */
export function createHiddenPageTarget(img: HTMLImageElement): MediaTarget | null {
  const srcUrl = img.currentSrc || img.src;
  if (!srcUrl || !img.isConnected || isShown(img)) return null;
  if (img.naturalWidth < MIN_HIDDEN_NATURAL_WIDTH || img.naturalHeight < MIN_HIDDEN_NATURAL_HEIGHT) return null;
  return { kind: 'img', imgElement: img, sourceElement: img, surfaceElement: img, anchorElement: img, srcUrl, hiddenBacking: false };
}
