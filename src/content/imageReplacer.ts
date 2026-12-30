import { knownCopy, originalCopy } from './originals';
import { drawOnCanvas } from './canvasPages';
import type { ChapterTranslationRecord } from './chapterZip';
import {
  findSharperSource,
  isPlaceholderSource,
  normalizeMediaUrl,
  reapplyMediaTargetStyles,
  resolveImageSource,
  type MediaTarget,
} from './mediaTargets';

const SELF_MUTATION_RESET_DELAY_MS = 50;
const MAX_PARENT_BG_SEARCH_DEPTH = 2;
const REVEALED_BACKING_OPACITY = '1';
const REVEALED_BACKING_Z_INDEX = '1';
const REVEALED_BACKING_POINTER_EVENTS = 'none';
export const IMAGE_DISPLAY_CHANGED_EVENT = 'lat-image-display-changed';

/** @returns Whether the element belongs to the chapter reader of this extension rather than to the site. */
export function isInChapterReader(element: Element): boolean {
  return element.closest('.lat-reader-modal') !== null;
}

/** Standard lazy-load attributes commonly used by host websites and CMSs */
export const LAZY_LOAD_ATTRIBUTES = [
  'data-src',
  'data-original',
  'data-lazy-src',
  'data-actual-src',
  'data-url',
  'data-origin',
  'data-full-image',
  'data-real-src',
];

// Track created same-origin Blob URLs to prevent memory leaks and allow eventual revocation
export const activeObjectUrls = new Set<string>();

// WeakMap holding active MutationObserver shields for each translated image element
export const activeShieldObservers = new WeakMap<HTMLImageElement, MutationObserver>();

// Guard flag suppressing internal MutationObservers during Lat DOM modifications
export let isSelfMutating = false;

/**
 * Runs a DOM mutation callback while temporarily suppressing internal MutationObservers
 * to avoid recursive event triggering or feedback loops.
 *
 * WORKAROUND: [SPA / Framework Mutation Loops] -> When mutating DOM attributes on images,
 * our own MutationObservers would catch the mutation and trigger duplicate handling or infinite loops.
 * Wrapping in isSelfMutating with a tick delay suppresses self-triggered mutations.
 *
 * @param fn - Callback performing DOM mutations.
 */
export function runSelfMutation(fn: () => void): void {
  isSelfMutating = true;
  try {
    fn();
  } finally {
    window.setTimeout(() => {
      isSelfMutating = false;
    }, SELF_MUTATION_RESET_DELAY_MS);
  }
}

/**
 * Converts a Base64 Data URL into a local same-origin Blob URL.
 * Adopts the XianScan production pattern to bypass strict inline data: CSP rules
 * and avoid multi-megabyte string bloat in DOM attributes.
 *
 * WORKAROUND: [CSP & DOM Bloat Mitigation] -> Storing multi-megabyte base64 strings
 * in raw img.src attributes causes memory pressure and triggers strict host site CSP
 * blocks (e.g. img-src without data:). Converting to a local same-origin blob: URL keeps
 * the DOM attribute footprint negligible and complies with host-origin image loading.
 *
 * @param dataUrl - Base64 data URL from the pipeline.
 * @returns Same-origin Blob URL or original data URL on error.
 */
export function createSafeBlobUrlFromData(dataUrl: string): string {
  try {
    if (!dataUrl.startsWith('data:')) return dataUrl;

    const parts = dataUrl.split(',');
    const mimeMatch = parts[0].match(/:(.*?);/);
    const mime = mimeMatch ? mimeMatch[1] : 'image/png';
    const binaryStr = atob(parts[1]);
    const len = binaryStr.length;
    const u8arr = new Uint8Array(len);
    for (let i = 0; i < len; i++) {
      u8arr[i] = binaryStr.charCodeAt(i);
    }
    const blob = new Blob([u8arr], { type: mime });
    const objUrl = URL.createObjectURL(blob);
    activeObjectUrls.add(objUrl);
    return objUrl;
  } catch (error) {
    console.warn('[Content Script] Failed to convert dataUrl to Blob URL, falling back to raw dataUrl:', error);
    return dataUrl;
  }
}

/**
 * Backs up original src, srcset, and lazy-loading attributes before stripping them,
 * preventing host site scripts and responsive loaders from overriding our replacement.
 *
 * WORKAROUND: [HTML5 Responsive Image Precedence] -> Under W3C/HTML5 specifications,
 * if an <img> contains a valid srcset attribute, the browser rendering engine evaluates
 * the srcset candidates first and completely ignores src. Merely updating img.src while
 * leaving srcset present causes the original image to continue displaying. We must back up
 * and wipe srcset = '' and remove the attribute.
 *
 * @param img - Target image element to sanitize.
 */
export function sanitizeImageAttributes(img: HTMLImageElement): void {
  if (!img.getAttribute('data-lat-orig-src')) {
    const shown = img.src || img.getAttribute('data-src') || '';
    // The page was translated from this sharper version (mediaTargets.ts): it is the original from now on.
    const sharper = findSharperSource(img);
    img.setAttribute('data-lat-orig-src', sharper || shown);
    img.setAttribute('data-lat-orig-srcset', sharper ? '' : img.srcset || '');
    if (sharper) img.setAttribute('data-lat-shown-src', shown);
  }

  for (const attr of LAZY_LOAD_ATTRIBUTES) {
    if (img.hasAttribute(attr)) {
      const val = img.getAttribute(attr);
      if (val && !img.hasAttribute(`data-lat-orig-${attr}`)) {
        img.setAttribute(`data-lat-orig-${attr}`, val);
      }
      img.removeAttribute(attr);
    }
  }

  // Clear responsive candidate set so browser engine renders src
  img.srcset = '';
  img.removeAttribute('srcset');
}

/**
 * Suppresses matching background-image on parent containers (common in Twitter/X media wrappers)
 * so the original image does not bleed through.
 *
 * @param img - Image element whose parent containers should be inspected.
 * @param surfaceElement - Visual container or wrapper element.
 */
export function suppressParentBackgroundImage(img: HTMLImageElement, surfaceElement: HTMLElement = img): void {
  let parent: HTMLElement | null = surfaceElement === img ? img.parentElement : surfaceElement;
  let depth = 0;
  const originalSource = normalizeMediaUrl(img.getAttribute('data-lat-orig-src') || resolveImageSource(img));
  while (parent && depth < MAX_PARENT_BG_SEARCH_DEPTH) {
    const bg = parent.style.backgroundImage || window.getComputedStyle(parent).backgroundImage;
    if (bg && bg !== 'none' && bg.includes('url(') && (!originalSource || bg.includes(originalSource) || surfaceElement === parent)) {
      if (!parent.hasAttribute('data-lat-orig-bg')) {
        parent.setAttribute('data-lat-orig-bg', parent.style.backgroundImage);
      }
      parent.setAttribute('data-lat-background-suppressed', 'true');
      parent.style.backgroundImage = 'none';
    }
    parent = parent.parentElement;
    depth++;
  }
}

/**
 * Attaches a MutationObserver shield to the translated image and visible media surface.
 * If a host framework (React/Vue) or lazy-loader reverts source, visibility, or background state,
 * the shield immediately restores the translated presentation.
 *
 * WORKAROUND: [SPA Virtual DOM Reconciliation Resets] -> Modern SPAs (Twitter/X, Reddit, Threads)
 * maintain their own internal component state. Whenever user interactions trigger a React re-render
 * (hovering, scrolling, liking, timeline stream updates), React's reconciliation loop compares the real
 * DOM against its virtual DOM and immediately reverts img.src back to the host CDN URL.
 * This shield intercepts any such reset on src/srcset and re-applies our translated URL immediately.
 *
 * @param img - The translated image element to protect.
 * @param safeUrl - The safe Blob/Data URL of the translated image.
 * @param surfaceElement - Visible media surface whose suppressed background must remain hidden.
 */
export function attachReversionShield(img: HTMLImageElement, safeUrl: string, surfaceElement: HTMLElement = img): void {
  const existingObserver = activeShieldObservers.get(img);
  if (existingObserver) {
    existingObserver.disconnect();
  }

  const observer = new MutationObserver((mutations) => {
    if (isSelfMutating) return;

    for (const mutation of mutations) {
      if (mutation.type === 'attributes') {
        const appliedSrc = img.getAttribute('data-lat-applied-src') || safeUrl;
        const origSrc = img.getAttribute('data-lat-orig-src');
        if (mutation.attributeName === 'src') {
          const currentSrc = img.getAttribute('src') || img.src;
          if (!currentSrc || currentSrc === appliedSrc) continue;

          // If user is previewing original image, do not revert back to translated
          if (
            img.getAttribute('data-lat-show-original') === 'true' ||
            surfaceElement.getAttribute('data-lat-show-original') === 'true'
          ) {
            continue;
          }

          // Check if host updated the element with a COMPLETELY NEW image (e.g. reader navigated to next page)
          // An SPA reset sets src back to origSrc. If new src is neither appliedSrc nor origSrc, it's a new image!
          const shownSrc = img.getAttribute('data-lat-shown-src');
          const isSameImageReset = Boolean(origSrc && (currentSrc === origSrc || currentSrc.includes(origSrc)))
            || Boolean(shownSrc && (img.src === shownSrc || img.src === origSrc));
          if (!isSameImageReset && !isPlaceholderSource(currentSrc)) {
            console.log('[Content Script] New image detected on recycled element; disconnecting shield and resetting translation state.');
            observer.disconnect();
            activeShieldObservers.delete(img);
            img.removeAttribute('data-lat-translated');
            img.removeAttribute('data-lat-applied-src');
            img.removeAttribute('data-lat-show-original');
            img.removeAttribute('data-lat-orig-src');
            img.removeAttribute('data-lat-orig-srcset');
            img.removeAttribute('data-lat-shown-src');
            img.removeAttribute('data-lat-job-id');
            surfaceElement.removeAttribute('data-lat-translated');
            surfaceElement.removeAttribute('data-lat-show-original');
            surfaceElement.removeAttribute('data-lat-job-id');
            continue;
          }

          console.log('[Content Script] Host SPA reset detected on src, restoring translated image.');
          runSelfMutation(() => {
            img.src = appliedSrc;
            img.srcset = '';
            img.removeAttribute('srcset');
            for (const attr of LAZY_LOAD_ATTRIBUTES) {
              img.removeAttribute(attr);
            }
            reapplyMediaTargetStyles(img, surfaceElement);
          });
        }
        if (mutation.attributeName === 'srcset' && img.srcset) {
          console.log('[Content Script] Host SPA restored srcset, clearing.');
          runSelfMutation(() => {
            img.srcset = '';
            img.removeAttribute('srcset');
          });
        }
        if (mutation.attributeName === 'style') {
          const imageStyleReverted = mutation.target === img;
          const surfaceStyleReverted = mutation.target === surfaceElement
            && surfaceElement.getAttribute('data-lat-background-suppressed') === 'true'
            && surfaceElement.style.backgroundImage !== 'none';
          if (imageStyleReverted || surfaceStyleReverted) {
            console.log('[Content Script] Host SPA reset detected on media style, restoring translated presentation.');
            runSelfMutation(() => reapplyMediaTargetStyles(img, surfaceElement));
          }
        }
      }
    }
  });

  observer.observe(img, {
    attributes: true,
    attributeFilter: ['src', 'srcset', 'style', ...LAZY_LOAD_ATTRIBUTES],
  });
  if (surfaceElement !== img) {
    observer.observe(surfaceElement, { attributes: true, attributeFilter: ['style'] });
  }

  activeShieldObservers.set(img, observer);
}

/**
 * Performs a resilient, native image replacement with SPA protection,
 * srcset clearing, lazy attribute stripping, and parent background suppression.
 *
 * @param target - The target MediaTarget in the DOM.
 * @param record - Already archived translation; DOM and ZIP share the same blob URL.
 */
export function replaceImageWithTranslation(target: MediaTarget, record: ChapterTranslationRecord): void {
  // The chapter reader draws its own pages from the finished translations; replacing them here as well would keep it from
  // showing the original again.
  if (isInChapterReader(target.surfaceElement)) return;
  const { imgElement: targetImg, sourceElement, surfaceElement, hiddenBacking, kind } = target;
  const { originalUrl, jobId, translatedUrl: safeUrl } = record;
  // Archive completed result before touching the DOM; registry owns referenced blob lifetimes.
  record.surfaceElement = surfaceElement;
  record.sourceElement = sourceElement;

  if (jobId) {
    sourceElement.setAttribute('data-lat-job-id', String(jobId));
    surfaceElement.setAttribute('data-lat-job-id', String(jobId));
  }

  runSelfMutation(() => {
    sourceElement.setAttribute('data-lat-applied-src', safeUrl);
    sourceElement.setAttribute('data-lat-translated', 'true');
    surfaceElement.setAttribute('data-lat-translated', 'true');
    if (targetImg) {
      sanitizeImageAttributes(targetImg);
      targetImg.setAttribute('data-lat-applied-src', safeUrl);
      targetImg.setAttribute('data-lat-translated', 'true');
      targetImg.src = safeUrl;
      targetImg.style.display = '';
      targetImg.style.filter = 'none';
      if (hiddenBacking) {
        if (!targetImg.hasAttribute('data-lat-orig-style')) targetImg.setAttribute('data-lat-orig-style', targetImg.getAttribute('style') || '');
        targetImg.setAttribute('data-lat-applied-opacity', REVEALED_BACKING_OPACITY);
        targetImg.setAttribute('data-lat-applied-z-index', REVEALED_BACKING_Z_INDEX);
        targetImg.setAttribute('data-lat-applied-pointer-events', REVEALED_BACKING_POINTER_EVENTS);
        targetImg.style.opacity = REVEALED_BACKING_OPACITY;
        targetImg.style.visibility = 'visible';
        targetImg.style.zIndex = REVEALED_BACKING_Z_INDEX;
        targetImg.style.pointerEvents = REVEALED_BACKING_POINTER_EVENTS;
      }
      suppressParentBackgroundImage(targetImg, surfaceElement);
      attachReversionShield(targetImg, safeUrl, surfaceElement);
    } else if (kind === 'background') {
      if (!surfaceElement.hasAttribute('data-lat-orig-bg')) surfaceElement.setAttribute('data-lat-orig-bg', surfaceElement.style.backgroundImage);
      surfaceElement.style.backgroundImage = `url("${safeUrl}")`;
    } else if (kind === 'canvas') {
      void drawOnCanvas(sourceElement as HTMLCanvasElement, originalUrl, safeUrl);
    } else {
      sourceElement.setAttribute('href', safeUrl);
      sourceElement.setAttributeNS('http://www.w3.org/1999/xlink', 'href', safeUrl);
    }
  });

  console.log(`[Content Script] Successfully replaced image for: ${originalUrl}`);
}

/**
 * Toggles an image between its translated version and its original artwork.
 *
 * @param target - Target media item in the DOM.
 * @param showOriginal - Whether to show the original image (true) or translated (false).
 * @param record - Optional translation record to update state on.
 */
export function toggleImageDisplay(target: MediaTarget, showOriginal: boolean, record?: ChapterTranslationRecord): void {
  const { imgElement: targetImg, sourceElement, surfaceElement, kind } = target;
  if (record) {
    record.showOriginal = showOriginal;
  }

  runSelfMutation(() => {
    if (showOriginal) {
      sourceElement.setAttribute('data-lat-show-original', 'true');
      surfaceElement.setAttribute('data-lat-show-original', 'true');

      if (targetImg) {
        targetImg.setAttribute('data-lat-show-original', 'true');
        // The restored <img> may be a backing element that never received the backup attrs;
        // fall through the source element and the archived record before the live src (which
        // may already be the translated blob). This is what made a rapid eye toggle freeze on
        // the translated image while its button state kept changing.
        const origSrc = targetImg.getAttribute('data-lat-orig-src')
          || sourceElement.getAttribute('data-lat-orig-src')
          || record?.originalUrl
          || target.srcUrl;
        const origSrcset = targetImg.getAttribute('data-lat-orig-srcset')
          || sourceElement.getAttribute('data-lat-orig-srcset');
        targetImg.src = knownCopy(origSrc) ?? origSrc;
        if (origSrc.startsWith('blob:') && !knownCopy(origSrc)) {
          targetImg.addEventListener('error', () => {
            void originalCopy(origSrc).then((copy) => {
              const wanted = targetImg.getAttribute('data-lat-show-original') === 'true' && targetImg.src === origSrc;
              if (copy && wanted) runSelfMutation(() => { targetImg.src = copy; });
            });
          }, { once: true });
        }
        if (origSrcset) {
          targetImg.srcset = origSrcset;
        }
        const origBg = surfaceElement.getAttribute('data-lat-orig-bg');
        if (origBg) {
          surfaceElement.style.backgroundImage = origBg;
        }
      } else if (kind === 'background') {
        const origBg = surfaceElement.getAttribute('data-lat-orig-bg') || '';
        surfaceElement.style.backgroundImage = origBg;
      } else if (kind === 'canvas') {
        void drawOnCanvas(sourceElement as HTMLCanvasElement, target.srcUrl, target.srcUrl);
      } else {
        const origSrc = sourceElement.getAttribute('data-lat-orig-src') || target.srcUrl;
        sourceElement.setAttribute('href', origSrc);
        sourceElement.setAttributeNS('http://www.w3.org/1999/xlink', 'href', origSrc);
      }
    } else {
      sourceElement.removeAttribute('data-lat-show-original');
      surfaceElement.removeAttribute('data-lat-show-original');
      if (targetImg) {
        targetImg.removeAttribute('data-lat-show-original');
      }

      const appliedSrc =
        sourceElement.getAttribute('data-lat-applied-src') ||
        targetImg?.getAttribute('data-lat-applied-src') ||
        surfaceElement.getAttribute('data-lat-applied-src') ||
        record?.translatedUrl;
      if (appliedSrc) {
        if (targetImg) {
          targetImg.src = appliedSrc;
          targetImg.srcset = '';
          targetImg.removeAttribute('srcset');
          suppressParentBackgroundImage(targetImg, surfaceElement);
          reapplyMediaTargetStyles(targetImg, surfaceElement);
        } else if (kind === 'background') {
          surfaceElement.style.backgroundImage = `url("${appliedSrc}")`;
        } else if (kind === 'canvas') {
          void drawOnCanvas(sourceElement as HTMLCanvasElement, target.srcUrl, appliedSrc);
        } else {
          sourceElement.setAttribute('href', appliedSrc);
          sourceElement.setAttributeNS('http://www.w3.org/1999/xlink', 'href', appliedSrc);
        }
      }
    }
  });

  document.dispatchEvent(new CustomEvent(IMAGE_DISPLAY_CHANGED_EVENT, {
    detail: { srcUrl: target.srcUrl, showOriginal },
  }));
}
