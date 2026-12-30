import { createRoot } from 'react-dom/client';
import { useEffect, useRef, useState, useCallback, useId, useMemo } from 'react';
import './content.css';
import { X, RotateCcw, Download } from 'lucide-react';
import type { PopupState, CropOverlayItem, ViewportSelection, SiteSelectorRule } from '../shared/types';
import { STORAGE_KEYS } from '../shared/constants';
import { getChapterScopeId, isDomainDisabled, findMatchingSiteRule, hasMangaReaderContainer } from '../shared/siteRules';
import {
  createChapterTranslationRegistry,
  estimateDataUrlBytes,
  createChapterExporter,
  type ChapterTranslationRecord,
  type ChapterImageRecord,
} from './chapterZip';
import ChapterReaderModal, { type ChapterReaderPage } from './ChapterReaderModal';
import ChapterReaderFloatingPill from './ChapterReaderFloatingPill';
import { originalCopy, readPageBlobImage } from './originals';
import { scanChapterPages, fastScrollPreload, type ScannedPageImage } from './scanner';
import { handleReadingKeydown, handleReadingKeyup, handleReadingCommand, type ReadingShortcutActions } from './readingShortcuts';
import {
  normalizeSelection,
  calculateCaptureSourceRect,
  computeCropBounds,
  cropCapturedDataUrl,
  waitForCleanFrames,
  saveLastCropSelection,
  loadLastCropSelection,
  type CropDragHandle,
} from './captureArea';
import { observeAnchorRect, placeControl } from './overlayPlacement';
import {
  collectQueryRoots,
  createStyleRevealedTarget,
  discoverAddedMediaTargets,
  discoverMediaTargets,
  normalizeMediaUrl,
  resolveHoverMediaTarget,
  resolveMediaTargetAtPoint,
  type MediaTarget,
} from './mediaTargets';
import { createHiddenPageTarget, inReadingOrder, planPagesAhead } from './aheadPlanner';
import { AHEAD_PAGES, NATIVE_ENGINE } from '../shared/variant';
import { GALLERY_AHEAD_PAGES, galleryAddress, isGalleryPicture, isGalleryPreview, pictureKey, PictureSet, samePicture } from '../shared/gallery';
import { currentGallery } from './galleryPages';
import { hasCanvasPages, hasNewPage, isPageCanvas } from './canvasPages';
import { askWithNeighbours, inStrip, type Neighbours } from './stripNeighbours';
import {
  createAutoTranslateRetryScheduler,
  isTargetAlreadyTranslated,
  shouldQueueAutoTranslateTarget,
} from './autoTranslateState';
import { ENGINE_DOWN_ERROR, ENGINE_DOWN_LABEL, formatCropTranslationError, isQueueFullError } from '../shared/translationErrors';
import {
  activeObjectUrls,
  isInChapterReader,
  createSafeBlobUrlFromData,
  IMAGE_DISPLAY_CHANGED_EVENT,
  isSelfMutating,
  replaceImageWithTranslation,
  toggleImageDisplay,
} from './imageReplacer';

// Minimum rendered dimensions prevent controls and thumbnails from entering the pipeline.
const IMAGE_SCAN_DEBOUNCE_MS = 300;
/** Delay between a picture finishing its download and the scan that queues it (groups pictures loading together). */
const IMAGE_LOAD_SCAN_DELAY_MS = 20;
/** Native variant: how often a scrolling reader tells the engine that a page will be needed. */
const NATIVE_WAKE_INTERVAL_MS = 1200;
/**
 * Koharu surgery (speed): Auto-Translate also queues images up to two screens ahead in reading
 * directions (down, and sideways for page-flip readers) and half a screen behind, so the next
 * pages are usually done before the reader reaches them.
 */
const AUTO_TRANSLATE_LOOKAHEAD = '50% 200% 200% 200%';
const CANVAS_CHECK_INTERVAL_MS = 400;

/** Shown smaller than this both ways, a picture is one of a list of covers or episodes: nobody reads it at that size. */
const THUMBNAIL_SIDE_PX = 300;

/** @returns Whether automatic mode should leave a picture alone because it is shown too small to be read. */
function isThumbnail(surface: Element): boolean {
  const { width, height } = surface.getBoundingClientRect();
  return width > 0 && width < THUMBNAIL_SIDE_PX && height < THUMBNAIL_SIDE_PX;
}

/** @returns How many pixels a page is away from the screen: 0 while any of it is visible. */
function distanceToScreen(surface: Element | undefined): number {
  if (!surface?.isConnected) return Infinity;
  const { left, right, top, bottom } = surface.getBoundingClientRect();
  return Math.max(0, left - window.innerWidth, -right) + Math.max(0, top - window.innerHeight, -bottom);
}
/**
 * Cap on pending incremental scan roots per mutation flush. Bursts beyond this size are
 * streaming content that is still settling; excess entries are dropped and stable
 * content is picked up by the next flush instead of walking the whole document.
 */
const MAX_MUTATION_BATCH_ROOTS = 48;
const HOVER_LEAVE_DELAY_MS = 150;
/** Groups the visibility changes of one scroll or page flip into one plan of the pages to translate next. */
const AHEAD_PLAN_DELAY_MS = 40;
/** Translated pages kept in this tab. They are JPEG blobs the browser moves to disk; beyond this no page is shown. */
const SESSION_PAGES_BYTE_LIMIT = 1024 * 1024 * 1024;
const CHAPTER_SCAN_INTERVAL_MS = 6000;
const CHAPTER_SCROLL_SCAN_DEBOUNCE_MS = 1500;
const TRANSLATE_CONTROL_SELECTOR = '[data-lat-translate-control]';
// Snappy feedback: 150ms delay avoids flickering on sub-100ms no-ops while catching all genuine model inits
const MODEL_INITIALIZATION_LABEL_DELAY_MS = 150;
const MODEL_INITIALIZATION_LABEL = 'Loading model…';
/** What the pipeline is loading, by stage. */
const MODEL_STAGE_LABELS: Record<string, string> = { ocr: 'Loading text recognition…', inpaint: 'Loading text removal…', translation: 'Loading the translator…', bubble: 'Loading bubble detection…' };
// How long the translate button keeps its visible failure state after a terminal error.
const TRANSLATION_FAILURE_VISIBLE_MS = 3000;
/** A reason with something to do about it stays long enough to be read. */
const ENGINE_DOWN_VISIBLE_MS = 12_000;
const TRANSLATION_FAILURE_LABEL = 'Failed, click to try again';

// In-memory registry mapping original/base image URLs to live DOM media targets
const mediaTargetRegistry = new Map<string, MediaTarget>();

/**
 * Registry size that triggers a detached-entry sweep on the next registration. Entries
 * whose source element left the DOM are dead weight (target resolution falls back to a
 * live document scan anyway), so dropping them keeps long feed sessions from pinning
 * recycled DOM subtrees in memory forever.
 */
const MAX_MEDIA_TARGET_REGISTRY_SIZE = 96;

/**
 * Removes registry entries whose source element is no longer attached to the document.
 *
 * @returns Nothing.
 */
function pruneDetachedMediaTargets(): void {
  for (const [key, target] of mediaTargetRegistry) {
    if (!target.sourceElement.isConnected) {
      mediaTargetRegistry.delete(key);
    }
  }
}

/**
 * Normalizes an image URL by stripping query parameters and hash fragments
 * to enable reliable matching when host CDNs dynamically change resolution flags.
 *
 * WORKAROUND: [Dynamic CDN Resolution Upgrades] -> Modern SPAs (Twitter, Reddit, etc.) dynamically
 * upgrade thumbnail URLs to high-res variants (e.g. ?name=medium -> ?name=large) while the background
 * translation pipeline is running. Exact string matching fails silently; stripping query parameters
 * allows matching the underlying image across quality upgrades.
 *
 * @param url - Raw image URL string.
 * @returns Cleaned URL without search query or hash parameters.
 */
function getNormalizedBaseUrl(url: string): string {
  return normalizeMediaUrl(url);
}

/**
 * Attaches a unique Lat tracking ID and registers a media target in the in-memory URL map.
 *
 * @param target - Media target and source URL to register.
 * @returns The assigned tracking ID.
 */
function registerMediaTarget(target: MediaTarget): string {
  const { sourceElement, srcUrl } = target;
  let latId = sourceElement.getAttribute('data-lat-id');
  if (!latId) {
    latId = `lat-${Math.random().toString(36).substring(2, 11)}`;
    sourceElement.setAttribute('data-lat-id', latId);
  }
  // Opportunistic sweep: prune detached entries once the registry grows past its cap so
  // scrolling long feeds cannot accumulate every scrolled-past media target forever.
  if (mediaTargetRegistry.size >= MAX_MEDIA_TARGET_REGISTRY_SIZE) {
    pruneDetachedMediaTargets();
  }
  mediaTargetRegistry.set(srcUrl, target);
  const normalized = getNormalizedBaseUrl(srcUrl);
  if (normalized) {
    mediaTargetRegistry.set(normalized, target);
  }
  return latId;
}

/**
 * Resolves a media target using a robust multi-tier fallback lookup:
 * 1. Direct in-memory registry reference when image and surface remain attached.
 * 2. Exact resolved-source match across native, responsive, and lazy attributes.
 * 3. Match on data-lat-orig-src attribute.
 * 4. Normalized base URL match (stripping CDN resolution parameters).
 *
 * @param originalUrl - The original image URL requested for translation.
 * @returns Resolved media target, or null if no matching image/surface pair exists in DOM.
 */
function resolveTargetMedia(originalUrl: string): MediaTarget | null {
  // Tier 1: Check in-memory registry
  const registered = mediaTargetRegistry.get(originalUrl);
  if (registered && registered.sourceElement.isConnected && registered.surfaceElement.isConnected) {
    if (registered.sourceElement instanceof HTMLImageElement) {
      const origSrc = registered.sourceElement.getAttribute('data-lat-orig-src');
      const appliedSrc = registered.sourceElement.getAttribute('data-lat-applied-src');
      const currentSrc = registered.sourceElement.currentSrc || registered.sourceElement.src || '';
      const matchesOrig = origSrc === originalUrl || (currentSrc && (currentSrc === originalUrl || currentSrc === appliedSrc));
      if (matchesOrig) {
        return registered;
      }
    } else {
      return registered;
    }
  }

  const normalized = getNormalizedBaseUrl(originalUrl);
  if (normalized) {
    const normRegistered = mediaTargetRegistry.get(normalized);
    if (normRegistered && normRegistered.sourceElement.isConnected && normRegistered.surfaceElement.isConnected) {
      if (normRegistered.sourceElement instanceof HTMLImageElement) {
        const origSrc = normRegistered.sourceElement.getAttribute('data-lat-orig-src');
        const appliedSrc = normRegistered.sourceElement.getAttribute('data-lat-applied-src');
        const currentSrc = normRegistered.sourceElement.currentSrc || normRegistered.sourceElement.src || '';
        const matchesOrig = origSrc === originalUrl || (currentSrc && (currentSrc === originalUrl || currentSrc === appliedSrc));
        if (matchesOrig) {
          return normRegistered;
        }
      } else {
        return normRegistered;
      }
    }
  }

  const targets = discoverMediaTargets();

  // Tier 2: Exact URL match across native, responsive, and lazy source attributes
  const exactMatch = targets.find((target) => target.srcUrl === originalUrl);
  if (exactMatch) return exactMatch;

  // Tier 3: Match on data-lat-orig-src attribute
  const origAttrMatch = targets.find((target) => target.sourceElement.getAttribute('data-lat-orig-src') === originalUrl);
  if (origAttrMatch) return origAttrMatch;

  // The same gallery page, served by another host
  const samePageMatch = isGalleryPicture(originalUrl) && targets.find((target) => samePicture(target.srcUrl, originalUrl));
  if (samePageMatch) return samePageMatch;

  // Tier 4: Match on normalized base URL
  return normalized
    ? targets.find((target) => getNormalizedBaseUrl(target.srcUrl) === normalized) || null
    : null;
}

export type TranslatedImageRecord = ChapterTranslationRecord;

/** In-memory registry keeping track of translated images and their finished state, including detached pages. */
/** @returns What the pages of one chapter share: the gallery, which has an address per page, otherwise the address. */
function currentSourcePage(): string {
  return galleryAddress(window.location.href) ? getChapterScopeId(window.location.href) : window.location.href;
}

export const translatedRegistry = createChapterTranslationRegistry({
  keyOf: pictureKey,
  maxSessionBytes: SESSION_PAGES_BYTE_LIMIT,
  getSourcePage: currentSourcePage,
  createTranslatedUrl: createSafeBlobUrlFromData,
  revokeTranslatedUrl: (url) => {
    if (!url.startsWith('blob:')) return;
    URL.revokeObjectURL(url);
    activeObjectUrls.delete(url);
  },
});
const chapterExporter = createChapterExporter({
  getRecords: translatedRegistry.getRecords,
  getSourcePage: currentSourcePage,
  getTitle: () => document.title,
});

/** @returns Whether the element shows a picture made by this extension rather than one of the site's. */
function showsOwnPicture(picture: HTMLImageElement): boolean {
  return activeObjectUrls.has(picture.src) || (picture.src !== '' && picture.src === picture.getAttribute('data-lat-applied-src'));
}

/** @returns The finished translation of this address, wherever in the tab's history it was made. */
function findFinishedTranslation(originalUrl: string): ChapterTranslationRecord | undefined {
  const here = translatedRegistry.get(originalUrl);
  if (here) return here;
  for (const record of translatedRegistry.getRecords()) if (samePicture(record.originalUrl, originalUrl)) return record;
  return undefined;
}

/**
 * Stores queue-time document context before translation can finish after navigation or detachment.
 * @param originalUrl - Requested image URL.
 * @param target - Page surface available at queue time.
 * @returns Nothing.
 */
function rememberChapterRequest(originalUrl: string, target: MediaTarget | null): void {
  translatedRegistry.remember(originalUrl, target ?? undefined);
}

// Native context-menu requests are queued by background, so capture their target before it detaches.
// Keep one unconfirmed candidate separate from real overlay requests; unrelated menu choices
// must not lock stale context for a later translation of the same URL.
document.addEventListener('contextmenu', (event) => {
  const target = resolveHoverMediaTarget(event as MouseEvent);
  if (target) translatedRegistry.rememberContextMenu(target.srcUrl, target);
}, true);

let cachedSiteRules: SiteSelectorRule[] = [];
export function getActiveCustomSelector(): string | undefined {
  return findMatchingSiteRule(window.location.hostname, cachedSiteRules)?.selector;
}

/**
 * Whether a blob: URL was created by this frame's page. Only that page can read it: the background
 * cannot fetch another origin's blob: URLs ("Failed to fetch"). MANGA Plus, for one, decrypts its
 * pages in the page and shows them as blob: images.
 */
function isOwnPageBlobUrl(url: string): boolean {
  if (!url.startsWith('blob:')) return false;
  try {
    return new URL(url).origin === window.location.origin;
  } catch {
    return false;
  }
}

// The background asks for page blob: images by tab; only the frame that owns the URL answers.
chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (message?.type !== 'READ_PAGE_IMAGE' || message?.target !== 'content' || message?.source !== 'background') return;
  const url = String(message.payload?.url ?? '');
  if (!isOwnPageBlobUrl(url)) return;
  readPageBlobImage(url).then(
    (dataUrl) => sendResponse({ status: 'success', dataUrl }),
    (error) => sendResponse({ status: 'error', error: error instanceof Error ? error.message : String(error) }),
  );
  return true;
});

// A whole chapter is asked for by address only: this frame knows which of its pictures belong to one strip.
chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (message?.type !== 'PAGE_NEIGHBOURS' || message?.target !== 'content' || message?.source !== 'background') return;
  const urls = new Set<string>((message.payload?.urls ?? []).map(String));
  const neighbours: Record<string, Neighbours> = {};
  for (const url of urls) {
    const img = resolveTargetMedia(url)?.imgElement;
    if (img) neighbours[url] = askWithNeighbours(img, url, true, (other) => !urls.has(other) || Boolean(findFinishedTranslation(other)));
  }
  if (Object.keys(neighbours).length > 0) sendResponse({ neighbours });
});

// Top-frame v1: popup explicitly targets frameId 0, so embedded readers cannot create multiple archives.
/**
 * The pages of the chapter in the tab: all of them where the site lists them (galleries), otherwise the ones on the page.
 *
 * @param customSelector - The user's own selector for this site.
 * @param whenKnown - Called when a list that was not there yet has arrived.
 * @returns Pages in reading order.
 */
function findChapterPages(customSelector?: string, whenKnown?: () => void): ScannedPageImage[] {
  const isTranslatedCheck = (url: string) => {
    const reg = translatedRegistry.get(url);
    return {
      isTranslated: Boolean(reg?.translatedUrl),
      translatedUrl: reg?.translatedUrl,
    };
  };
  const gallery = currentGallery(window.location.href, whenKnown);
  if (!gallery) return scanChapterPages(document, customSelector, isTranslatedCheck);
  return gallery.pages.map((page) => ({
    id: page.url, url: page.url, width: page.width, height: page.height, top: page.number, left: 0, ...isTranslatedCheck(page.url),
  }));
}

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (message?.target !== 'content' || message?.source !== 'popup' || message?.request !== true) return;
  if (message.type === 'GET_CHAPTER_ZIP_STATUS') {
    sendResponse(chapterExporter.getStatus());
    return;
  }
  if (message.type === 'EXPORT_CHAPTER_ZIP') {
    void chapterExporter.exportChapter(message.payload?.records).then(sendResponse).catch((error) => {
      console.error('[Chapter ZIP] Message failed:', error);
      sendResponse({ ...chapterExporter.getStatus(), phase: 'error', busy: false, message: 'ZIP export failed. Nothing downloaded.' });
    });
    return true;
  }
  if (message.type === 'OPEN_CHAPTER_READER') {
    document.dispatchEvent(
      new CustomEvent('lat-open-chapter-reader', {
        detail: message.payload,
      })
    );
    sendResponse({ status: 'success' });
    return;
  }
  if (message.type === 'SCAN_CHAPTER_PAGES') {
    const pages = findChapterPages(getActiveCustomSelector());
    sendResponse({ status: 'success', pages });
    return;
  }
  if (message.type === 'FAST_SCROLL_PRELOAD') {
    const isTranslatedCheck = (url: string) => {
      const reg = translatedRegistry.get(url);
      return {
        isTranslated: Boolean(reg?.translatedUrl),
        translatedUrl: reg?.translatedUrl,
      };
    };
    void fastScrollPreload(document, getActiveCustomSelector(), isTranslatedCheck)
      .then((pages) => {
        sendResponse({ status: 'success', pages });
      })
      .catch((err) => {
        console.warn('[Scanner] Fast scroll preload failed:', err);
        sendResponse({ status: 'error', error: String(err), pages: [] });
      });
    return true;
  }
});

type OverlayImage = MediaTarget & {
  overlayId: string;
};

// Stable identity per overlay surface: React keys in persistent mode and hover state comparisons
// must not churn when the same image is re-discovered. Kept in a WeakMap instead of an inline
// `anchor-name` style so Lat never mutates host CSS anchor bookkeeping (the control is placed
// from measured rects — see overlayPlacement.ts).
const overlayIds = new WeakMap<HTMLElement, string>();

/**
 * Gets the stable overlay identity for an image surface.
 *
 * @param element - Image element hosting the translate control.
 * @returns Stable per-element overlay id.
 */
function getOverlayId(element: HTMLElement): string {
  let overlayId = overlayIds.get(element);
  if (!overlayId) {
    overlayId = `lat-img-${Math.random().toString(36).substring(2, 11)}`;
    overlayIds.set(element, overlayId);
  }
  return overlayId;
}

/**
 * Renders a floating translation button anchored to an image.
 *
 * @param props - Button state and callbacks.
 * @param props.srcUrl - Image URL to translate.
 * @param props.anchorElement - The anchor element whose viewport rect drives the scroll clamp.
 * @param props.isTranslating - Whether this image has a pending translation job.
 * @param props.onTranslate - Queues translation for this image.
 * @returns Floating translate button.
 */
function TranslateButton({
  target: image,
  srcUrl,
  anchorElement,
  isTranslating,
  onTranslate,
}: {
  target: OverlayImage;
  srcUrl: string;
  anchorElement: HTMLElement;
  isTranslating: boolean;
  onTranslate: (srcUrl: string) => void;
}) {
  const buttonRef = useRef<HTMLDivElement>(null);
  const initializationDelayRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const activeInitializationJobIdRef = useRef<number | null>(null);
  const failureResetTimeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const initializationLabelId = useId();
  const [localTranslating, setLocalTranslating] = useState(false);
  const [showInitializationLabel, setShowInitializationLabel] = useState(false);
  const [initializationText, setInitializationText] = useState<string>(MODEL_INITIALIZATION_LABEL);
  // Visible failure feedback: terminal errors used to reset silently, so a dead queue
  // looked like nothing happened. The button shows the failure briefly, then returns to
  // its idle look so the next click reads as a retry.
  const [hasFailed, setHasFailed] = useState(false);
  const [failureLabel, setFailureLabel] = useState(TRANSLATION_FAILURE_LABEL);
  // The translated <img> carries a blob src; the backup attr is the durable registry key.
  // Using the live src here lost the record after hover re-resolution and made the eye button
  // toggle its local state while the image stayed translated.
  const registryUrl = image.sourceElement.getAttribute('data-lat-orig-src') || srcUrl;
  const activeTranslating = isTranslating || localTranslating;

  const isElementTranslated = useCallback(() => {
    // 1. Direct registry check (primary ground truth for current session)
    const reg = translatedRegistry.get(registryUrl);
    if (reg?.translatedUrl) {
      return true;
    }

    // 2. DOM attribute check on anchorElement or inner img
    if (anchorElement.getAttribute('data-lat-translated') === 'true') {
      return true;
    }

    const img = anchorElement instanceof HTMLImageElement ? anchorElement : anchorElement.querySelector('img');
    if (img && img.getAttribute('data-lat-translated') === 'true') {
      return true;
    }

    // 3. MediaTarget resolution fallback
    const target = resolveTargetMedia(registryUrl);
    if (
      target?.sourceElement?.getAttribute('data-lat-translated') === 'true' ||
      target?.surfaceElement?.getAttribute('data-lat-translated') === 'true'
    ) {
      return true;
    }

    return false;
  }, [anchorElement, srcUrl, registryUrl]);

  const [isTranslated, setIsTranslated] = useState(isElementTranslated);
  const [showOriginal, setShowOriginal] = useState(() => {
    return Boolean(
      translatedRegistry.get(registryUrl)?.showOriginal ||
      anchorElement.getAttribute('data-lat-show-original') === 'true'
    );
  });
  const [jobId, setJobId] = useState<number | null>(() => {
    const reg = translatedRegistry.get(registryUrl)?.jobId;
    if (reg) return reg;
    const attr = anchorElement.getAttribute('data-lat-job-id');
    return attr ? Number(attr) : null;
  });

  /**
   * Resolves the target captured when this control was mounted. Re-resolving by URL after
   * translation can return a different/recycled element whose original backup is missing;
   * the mounted target is the one whose hover state and eye toggle the user is looking at.
   *
   * @returns Live target for this control, or a URL fallback when it detached.
   */
  const resolveLiveTarget = useCallback((): OverlayImage | null => {
    if (image.sourceElement?.isConnected && image.surfaceElement?.isConnected) return image;
    const fallback = resolveTargetMedia(srcUrl);
    return fallback ? { ...fallback, overlayId: getOverlayId(fallback.surfaceElement) } : null;
  }, [image, srcUrl]);

  useEffect(() => {
    const update = () => {
      const reg = translatedRegistry.get(registryUrl);
      if (reg?.translatedUrl && !reg.showOriginal && anchorElement.getAttribute('data-lat-show-original') !== 'true') {
        const isDomApplied = anchorElement.getAttribute('data-lat-translated') === 'true' ||
          (anchorElement instanceof HTMLImageElement ? anchorElement.getAttribute('data-lat-translated') === 'true' : anchorElement.querySelector('img')?.getAttribute('data-lat-translated') === 'true');
        if (!isDomApplied) {
          const target = resolveLiveTarget();
          if (target) {
            replaceImageWithTranslation(target, reg);
          }
        }
      }

      setIsTranslated(isElementTranslated());
      const domShowOriginal = anchorElement.getAttribute('data-lat-show-original') === 'true' ||
        (anchorElement instanceof HTMLImageElement ? false : anchorElement.querySelector('img')?.getAttribute('data-lat-show-original') === 'true');
      setShowOriginal(reg ? Boolean(reg.showOriginal) : domShowOriginal);
      const regJobId = reg?.jobId;
      const attr = anchorElement.getAttribute('data-lat-job-id');
      setJobId(regJobId ?? (attr ? Number(attr) : null));
    };

    update();

    const observer = new MutationObserver(update);
    observer.observe(anchorElement, {
      attributes: true,
      attributeFilter: ['src', 'data-lat-translated', 'data-lat-applied-src', 'data-lat-show-original'],
    });

    const img = anchorElement instanceof HTMLImageElement ? null : anchorElement.querySelector('img');
    if (img) {
      observer.observe(img, {
        attributes: true,
        attributeFilter: ['src', 'data-lat-translated', 'data-lat-applied-src', 'data-lat-show-original'],
      });
    }

    return () => observer.disconnect();
  }, [srcUrl, registryUrl, anchorElement, isElementTranslated, resolveLiveTarget]);

  useEffect(() => {
    /**
     * Keeps finished controls aligned with keyboard-driven display changes.
     * @param event - Image display event containing the changed original URL.
     * @returns Nothing.
     */
    const handleDisplayChange = (event: Event): void => {
      const detail = (event as CustomEvent<{ srcUrl: string; showOriginal: boolean }>).detail;
      if (
        detail?.srcUrl === srcUrl ||
        detail?.srcUrl === registryUrl ||
        (detail?.srcUrl && normalizeMediaUrl(detail.srcUrl) === normalizeMediaUrl(registryUrl))
      ) {
        setShowOriginal(detail.showOriginal);
      }
    };
    document.addEventListener(IMAGE_DISPLAY_CHANGED_EVENT, handleDisplayChange);
    return () => document.removeEventListener(IMAGE_DISPLAY_CHANGED_EVENT, handleDisplayChange);
  }, [srcUrl, registryUrl]);

  const handleToggleOriginal = useCallback((e?: React.MouseEvent) => {
    if (e) {
      e.preventDefault();
      e.stopPropagation();
    }
    const nextShowOriginal = !showOriginal;
    const target = resolveLiveTarget();
    // Never flip the icon when the DOM target is gone: that was the visible half of the
    // freeze bug (button state changed, image did not). The control will remount when the
    // image comes back.
    if (!target) return;
    const record = translatedRegistry.get(registryUrl) || translatedRegistry.get(target.srcUrl);
    if (record) {
      record.showOriginal = nextShowOriginal;
    }
    setShowOriginal(nextShowOriginal);
    toggleImageDisplay(target, nextShowOriginal, record);
  }, [showOriginal, registryUrl, resolveLiveTarget]);

  const handleDownload = useCallback((e: React.MouseEvent) => {
    e.preventDefault();
    e.stopPropagation();
    const target = resolveLiveTarget();
    const downloadUrl =
      target?.sourceElement.getAttribute('data-lat-applied-src') ||
      translatedRegistry.get(registryUrl)?.translatedUrl;
    if (!downloadUrl) return;

    const link = document.createElement('a');
    link.href = downloadUrl;
    link.download = `lat-${jobId ?? Date.now()}.png`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  }, [jobId, registryUrl, resolveLiveTarget]);

  // WORKAROUND: [Overlay shells beat CSS anchor positioning] -> anchor() offsets go stale inside
  // an intermediate scroll container and can resolve against the wrong coordinate space when the
  // anchor sits in a fixed viewer overlay, which put the button at the viewport origin on layered
  // manga readers. The control is placed from measured rects instead, through one shared animation
  // frame tracker, so it follows nested scrollers, host layout shifts, and viewer transitions.
  // Tall-strip clamping (the image's top edge scrolled above the viewport) lives in
  // computeControlPosition so both modes share the same placement math.
  useEffect(() => {
    const button = buttonRef.current;
    if (!button || !anchorElement) return;

    const updatePosition = (): void => placeControl(button, anchorElement.getBoundingClientRect());
    updatePosition();
    return observeAnchorRect(anchorElement, updatePosition);
  }, [anchorElement]);

  useEffect(() => {
    /**
     * Clears pending and visible model-initialization feedback for this image.
     *
     * @returns Nothing.
     */
    const clearInitializationFeedback = (): void => {
      if (initializationDelayRef.current !== null) {
        clearTimeout(initializationDelayRef.current);
        initializationDelayRef.current = null;
      }
      setShowInitializationLabel(false);
    };

    /**
     * Handles addressed lifecycle and terminal events for this image translation.
     *
     * @param message - Runtime event forwarded by background.
     * @returns Nothing.
     */
    const handleMessage = (message: any): void => {
      if (
        message.type === 'MODEL_INITIALIZATION' &&
        message.target === 'content' &&
        message.source === 'background' &&
        message.event === true &&
        message.payload?.originalUrl === srcUrl
      ) {
        const eventJobId = message.payload.jobId;
        if (!Number.isInteger(eventJobId)) return;
        if (message.payload.phase === 'started') {
          clearInitializationFeedback();
          activeInitializationJobIdRef.current = eventJobId;
          const label = MODEL_STAGE_LABELS[message.payload.stage] ?? MODEL_INITIALIZATION_LABEL;
          setInitializationText(label);
          initializationDelayRef.current = setTimeout(() => {
            initializationDelayRef.current = null;
            if (activeInitializationJobIdRef.current === eventJobId) setShowInitializationLabel(true);
          }, MODEL_INITIALIZATION_LABEL_DELAY_MS);
        } else if (
          message.payload.phase === 'finished' &&
          activeInitializationJobIdRef.current === eventJobId
        ) {
          activeInitializationJobIdRef.current = null;
          clearInitializationFeedback();
        }
        return;
      }

      if ((message.type === 'IMAGE_TRANSLATED' || message.type === 'TRANSLATION_ERROR') && message.payload) {
        if (samePicture(message.payload.originalUrl, srcUrl)) {
          setLocalTranslating(false);
          clearInitializationFeedback();
          if (failureResetTimeoutRef.current !== null) {
            clearTimeout(failureResetTimeoutRef.current);
            failureResetTimeoutRef.current = null;
          }
          if (message.type === 'TRANSLATION_ERROR') {
            const engineDown = message.payload.error === ENGINE_DOWN_ERROR;
            setFailureLabel(engineDown ? ENGINE_DOWN_LABEL : TRANSLATION_FAILURE_LABEL);
            setHasFailed(true);
            failureResetTimeoutRef.current = setTimeout(() => {
              failureResetTimeoutRef.current = null;
              setHasFailed(false);
            }, engineDown ? ENGINE_DOWN_VISIBLE_MS : TRANSLATION_FAILURE_VISIBLE_MS);
          } else {
            setHasFailed(false);
            setIsTranslated(true);
            setShowOriginal(false);
            if (message.payload.jobId) {
              setJobId(message.payload.jobId);
            }
          }
        }
      }
    };

    try {
      if (chrome.runtime?.id) {
        chrome.runtime.onMessage.addListener(handleMessage);
        return () => {
          clearInitializationFeedback();
          if (failureResetTimeoutRef.current !== null) {
            clearTimeout(failureResetTimeoutRef.current);
            failureResetTimeoutRef.current = null;
          }
          try {
            if (chrome.runtime?.id) {
              chrome.runtime.onMessage.removeListener(handleMessage);
            }
          } catch (e) {}
        };
      }
    } catch (e) {}
  }, [srcUrl]);

  const finished = isTranslated && !activeTranslating;
  return (
    <div ref={buttonRef} className="lat-translate-control" data-lat-translate-control="true" data-lat-src-url={registryUrl}>
      <button
        id="lat-translate-btn"
        type="button"
        data-lat-translate-button="true"
        data-lat-translate-failed={hasFailed ? 'true' : 'false'}
        onClick={(event) => {
          event.preventDefault();
          event.stopPropagation();
          if (hasFailed) {
            if (failureResetTimeoutRef.current !== null) {
              clearTimeout(failureResetTimeoutRef.current);
              failureResetTimeoutRef.current = null;
            }
            setHasFailed(false);
          }
          setLocalTranslating(true);
          onTranslate(registryUrl);
        }}
        disabled={activeTranslating}
        className={activeTranslating ? 'lat-working' : finished && !hasFailed ? 'lat-icon-btn' : undefined}
        aria-label={hasFailed ? failureLabel : finished ? 'Translate again' : undefined}
        title={finished && !hasFailed ? 'Translate again' : undefined}
        aria-describedby={showInitializationLabel && !hasFailed ? initializationLabelId : undefined}
      >
        {hasFailed ? failureLabel
          : activeTranslating ? <span id={initializationLabelId} role="status">{showInitializationLabel ? initializationText : 'Translating'}</span>
            : finished ? <RotateCcw size={15} aria-hidden="true" /> : 'Translate'}
      </button>
      {finished && (
        <div className="lat-finished-actions" data-lat-finished-actions="true">
          <button type="button" data-lat-toggle-btn="true" data-lat-showing={showOriginal ? 'original' : 'translated'} onClick={handleToggleOriginal}>
            {showOriginal ? 'Show translation' : 'Show original'}
          </button>
          <button type="button" data-lat-download-btn="true" className="lat-icon-btn" onClick={handleDownload} title="Download translated picture" aria-label="Download translated picture">
            <Download size={15} aria-hidden="true" />
          </button>
        </div>
      )}
    </div>
  );
}

interface ScreenSnipperProps {
  onComplete: (selection: ViewportSelection) => void;
  onCancel: () => void;
}

function ScreenSnipper({ onComplete, onCancel }: ScreenSnipperProps) {
  const [startPos, setStartPos] = useState<{ x: number; y: number } | null>(null);
  const [currentPos, setCurrentPos] = useState<{ x: number; y: number } | null>(null);

  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        onCancel();
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [onCancel]);

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    const pos = { x: e.clientX, y: e.clientY };
    setStartPos(pos);
    setCurrentPos(pos);
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {}
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!startPos) return;
    e.preventDefault();
    e.stopPropagation();
    setCurrentPos({ x: e.clientX, y: e.clientY });
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!startPos || !currentPos) {
      onCancel();
      return;
    }
    e.preventDefault();
    e.stopPropagation();
    try {
      e.currentTarget.releasePointerCapture(e.pointerId);
    } catch {}

    const selection = normalizeSelection(
      startPos,
      currentPos,
      { width: window.innerWidth, height: window.innerHeight }
    );

    if (selection) {
      onComplete(selection);
    } else {
      onCancel();
    }
  };

  const activeSelection = startPos && currentPos
    ? normalizeSelection(startPos, currentPos, { width: window.innerWidth, height: window.innerHeight })
    : null;

  return (
    <div
      className="lat-snipper-backdrop"
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
    >
      <div className="lat-snipper-hint">Drag to select the area to translate. Esc to cancel.</div>
      {activeSelection && (
        <div
          className="lat-snipper-selection"
          style={{
            left: `${activeSelection.left}px`,
            top: `${activeSelection.top}px`,
            width: `${activeSelection.width}px`,
            height: `${activeSelection.height}px`,
          }}
        />
      )}
    </div>
  );
}

interface CropOverlayBoxProps {
  crop: CropOverlayItem;
  onTranslate: (id: string) => void;
  onReset: (id: string) => void;
  onGeometryChange: (id: string, bounds: { left: number; top: number; width: number; height: number }) => void;
  onToggleOriginal: (id: string) => void;
  onRemove: (id: string) => void;
}

const CROP_RESIZE_HANDLES: Array<{ handle: CropDragHandle; className: string }> = [
  { handle: 'n', className: 'lat-resize-n' },
  { handle: 'e', className: 'lat-resize-e' },
  { handle: 's', className: 'lat-resize-s' },
  { handle: 'w', className: 'lat-resize-w' },
  { handle: 'nw', className: 'lat-resize-nw' },
  { handle: 'ne', className: 'lat-resize-ne' },
  { handle: 'se', className: 'lat-resize-se' },
  { handle: 'sw', className: 'lat-resize-sw' },
];

function CropOverlayBox({ crop, onTranslate, onReset, onGeometryChange, onToggleOriginal, onRemove }: CropOverlayBoxProps) {
  const isEditable = crop.status === 'draft' || crop.status === 'failed';
  const isTranslating = crop.status === 'capturing' || crop.status === 'translating';
  const displayUrl = crop.showOriginal ? crop.originalDataUrl : (crop.translatedDataUrl || crop.originalDataUrl);
  const [initFeedback, setInitFeedback] = useState<string | null>(null);
  const dragRef = useRef<{
    handle: CropDragHandle;
    startClientX: number;
    startClientY: number;
    initial: { left: number; top: number; width: number; height: number };
  } | null>(null);

  useEffect(() => {
    const handleMessage = (message: any) => {
      if (
        message.type === 'MODEL_INITIALIZATION' &&
        message.target === 'content' &&
        message.source === 'background' &&
        message.event === true &&
        message.payload?.requestId === crop.id
      ) {
        if (message.payload.phase === 'started') {
          setInitFeedback(MODEL_STAGE_LABELS[message.payload.stage] ?? MODEL_INITIALIZATION_LABEL);
        } else if (message.payload.phase === 'finished') {
          setInitFeedback(null);
        }
      }
    };
    chrome.runtime.onMessage.addListener(handleMessage);
    return () => chrome.runtime.onMessage.removeListener(handleMessage);
  }, [crop.id]);

  const beginInteraction = (event: React.PointerEvent<HTMLDivElement>, handle: CropDragHandle) => {
    if (event.button !== 0 || (handle !== 'move' && !isEditable)) return;
    event.preventDefault();
    event.stopPropagation();
    // Crop windows are screen-pinned (viewport coordinates): pointer deltas use
    // raw client coordinates so scrolling during or between drags never shifts
    // the window's on-screen anchor.
    dragRef.current = {
      handle,
      startClientX: event.clientX,
      startClientY: event.clientY,
      initial: { left: crop.left, top: crop.top, width: crop.width, height: crop.height },
    };
    event.currentTarget.setPointerCapture(event.pointerId);
  };

  const updateInteraction = (event: React.PointerEvent<HTMLDivElement>) => {
    const drag = dragRef.current;
    if (!drag) return;
    event.preventDefault();
    event.stopPropagation();
    // Clamp to the viewport: a pinned window must stay reachable on screen,
    // even when the document is far taller than the viewport.
    onGeometryChange(crop.id, computeCropBounds(
      drag.initial,
      drag.handle,
      event.clientX - drag.startClientX,
      event.clientY - drag.startClientY,
      { width: window.innerWidth, height: window.innerHeight }
    ));
  };

  const endInteraction = (event: React.PointerEvent<HTMLDivElement>) => {
    dragRef.current = null;
    try {
      event.currentTarget.releasePointerCapture(event.pointerId);
    } catch {}
  };

  return (
    <div
      className={`lat-crop-overlay ${isEditable ? 'lat-crop-editable' : 'lat-crop-frozen'}`}
      style={{
        left: `${crop.left}px`,
        top: `${crop.top}px`,
        width: `${crop.width}px`,
        height: `${crop.height}px`,
      }}
      onPointerDown={(event) => beginInteraction(event, 'move')}
      onPointerMove={updateInteraction}
      onPointerUp={endInteraction}
      onPointerCancel={endInteraction}
    >
      <div
        className={`lat-crop-toolbar ${crop.top < 44 ? 'lat-crop-toolbar-inside' : ''}`}
        onPointerDown={(event) => event.stopPropagation()}
      >
        {isEditable && <button type="button" data-lat-crop="translate" onClick={() => onTranslate(crop.id)}>Translate this area</button>}
        {crop.status === 'completed' && crop.originalDataUrl && (
          <button type="button" data-lat-crop="toggle" onClick={() => onToggleOriginal(crop.id)}>{crop.showOriginal ? 'Show translation' : 'Show original'}</button>
        )}
        {crop.status === 'completed' && <button type="button" data-lat-crop="reset" onClick={() => onReset(crop.id)}>Select again</button>}
        <button type="button" data-lat-crop="close" onClick={() => onRemove(crop.id)} title="Close" aria-label="Close"><X size={16} aria-hidden="true" /></button>
      </div>

      {displayUrl && <img src={displayUrl} alt="Selected area" className="lat-crop-overlay-img" draggable={false} />}

      {isTranslating && crop.originalDataUrl && <div className="lat-crop-note" role="status">{initFeedback || 'Translating…'}</div>}

      {crop.status === 'failed' && crop.error && <div className="lat-crop-note lat-bad" role="alert">{crop.error}</div>}

      {isEditable && CROP_RESIZE_HANDLES.map(({ handle, className }) => (
        <div
          key={handle}
          className={`lat-crop-resize-handle ${className}`}
          onPointerDown={(event) => beginInteraction(event, handle)}
          aria-hidden="true"
        />
      ))}
    </div>
  );
}

/**
 * Manages automatic image detection plus hover/persistent manual translation overlays.
 *
 * @returns Collection of active translation buttons or null in idle Hover mode.
 */
function GlobalOverlay() {
  const [isEnabled, setIsEnabled] = useState<boolean>(true);
  const [activeImg, setActiveImg] = useState<OverlayImage | null>(null);
  const [consistentImages, setConsistentImages] = useState<OverlayImage[]>([]);
  const [mode, setMode] = useState<'hover' | 'persistent'>('hover');
  const [autoTranslate, setAutoTranslate] = useState(false);
  // Tracks every URL with a pending translation job. A Set (not a single slot) keeps
  // concurrent jobs from clobbering each other's UI state: with a single value, finishing
  // job B cleared the spinner that a still-queued job A was showing.
  const [translatingUrls, setTranslatingUrls] = useState<Set<string>>(new Set());
  // One mounted control per queued image. Hover mode used to expose only the currently
  // hovered image, so moving the pointer off a job removed its spinner while the job kept
  // running. The map keeps each pending control pinned to its own target until completion.
  const [pendingImages, setPendingImages] = useState<Map<string, OverlayImage>>(() => new Map());
  const [isSnipping, setIsSnipping] = useState<boolean>(false);
  const [crops, setCrops] = useState<CropOverlayItem[]>([]);
  const [isReaderOpen, setIsReaderOpen] = useState<boolean>(false);
  const [isPillDismissed, setIsPillDismissed] = useState<boolean>(false);
  const [chapterPages, setChapterPages] = useState<ChapterReaderPage[]>([]);
  const [isTranslatingChapter, setIsTranslatingChapter] = useState<boolean>(false);
  const isCustomReaderRef = useRef<boolean>(false);
  // Latest chapter page count for interval callbacks, so the recurring chapter scan does
  // not need chapterPages.length in its dependency array (which would recreate the
  // interval and scroll listener every time a new page is detected).
  const chapterPagesCountRef = useRef(chapterPages.length);
  chapterPagesCountRef.current = chapterPages.length;

  const activeImgRef = useRef(activeImg);
  const translatingUrlsRef = useRef(translatingUrls);
  const siteRulesRef = useRef<SiteSelectorRule[]>([]);
  // Last known pointer position for scroll-driven hover re-resolution (scroll fires no
  // mouse events, so the hover target must be re-derived from the last cursor position).
  const lastCursorPositionRef = useRef<{ x: number; y: number } | null>(null);
  activeImgRef.current = activeImg;
  translatingUrlsRef.current = translatingUrls;

  /** Resolves the custom image selector for this domain if configured in site rules. */
  const getActiveCustomSelector = (): string | undefined => {
    return findMatchingSiteRule(window.location.hostname, siteRulesRef.current)?.selector;
  };

  const refreshChapterPagesRef = useRef<(() => void) | null>(null);
  /** Scans the document for all comic chapter pages and keeps translation states updated. */
  const refreshChapterPages = useCallback(() => {
    const scanned = findChapterPages(getActiveCustomSelector(), () => {
      if (!isCustomReaderRef.current) refreshChapterPagesRef.current?.();
    });
    setChapterPages(scanned);
    return scanned;
  }, []);

  refreshChapterPagesRef.current = refreshChapterPages;

  useEffect(() => {
    if (!isEnabled) return;
    if (!isReaderOpen && !isCustomReaderRef.current) {
      refreshChapterPages();
    }

    let scrollTimeoutId: number | null = null;
    const handleScroll = () => {
      if (isReaderOpen || isCustomReaderRef.current) return;
      if (scrollTimeoutId !== null) window.clearTimeout(scrollTimeoutId);
      scrollTimeoutId = window.setTimeout(() => {
        scrollTimeoutId = null;
        if (!isReaderOpen && !isCustomReaderRef.current) refreshChapterPages();
      }, CHAPTER_SCROLL_SCAN_DEBOUNCE_MS);
    };

    window.addEventListener('scroll', handleScroll, { passive: true });

    // Only run recurring scans on recognized manga reader pages (custom rule, reader container,
    // or already detected >= 2 chapter pages). Non-reader sites like X.com/Twitter are skipped to prevent idle lag.
    // The page count is read through a ref so a growing chapter does not tear down and
    // recreate the interval and scroll listener on every detected page.
    const interval = setInterval(() => {
      if (typeof document !== 'undefined' && document.hidden) return;
      if (isReaderOpen || isCustomReaderRef.current) return;
      const isReaderSite = Boolean(getActiveCustomSelector())
        || hasMangaReaderContainer(document)
        || chapterPagesCountRef.current >= 2
        || galleryAddress(window.location.href) !== null;
      if (isReaderSite) {
        refreshChapterPages();
      }
    }, CHAPTER_SCAN_INTERVAL_MS);

    return () => {
      clearInterval(interval);
      window.removeEventListener('scroll', handleScroll);
      if (scrollTimeoutId !== null) window.clearTimeout(scrollTimeoutId);
    };
  }, [isEnabled, isReaderOpen, refreshChapterPages]);

  const handleTranslateChapter = useCallback(async (requested: string[]) => {
    const urls = requested.filter((url) => !activeObjectUrls.has(url));
    if (urls.length === 0) return;
    setIsTranslatingChapter(true);

    for (const url of urls) {
      rememberChapterRequest(url, resolveTargetMedia(url));
    }

    setChapterPages((prev) =>
      prev.map((page) =>
        urls.includes(page.url) && !page.isTranslated
          ? { ...page, status: 'queued' as const }
          : page
      )
    );

    try {
      const response = await chrome.runtime.sendMessage({
        type: 'BATCH_QUEUE_TRANSLATIONS',
        payload: { urls },
      });
      // The background resolves (does not reject) with { status: 'error' } when the
      // extension or domain is disabled; no jobs exist then, so no TRANSLATION_RESULT
      // events would ever clear the spinner and queued page states below.
      if (response?.status === 'error') {
        console.warn('[Content Script] Batch chapter translation rejected:', response.error);
        setIsTranslatingChapter(false);
        setChapterPages((prev) =>
          prev.map((page) =>
            urls.includes(page.url) && page.status === 'queued' && !page.isTranslated
              ? { ...page, status: 'error' as const }
              : page
          )
        );
      }
    } catch (err) {
      console.warn('[Content Script] Failed to dispatch batch chapter translation:', err);
      setIsTranslatingChapter(false);
    }
  }, []);

  useEffect(() => {
    const handleOpenReader = async (event: Event) => {
      const customEvent = event as CustomEvent<{ pages?: ChapterReaderPage[] } | undefined>;
      if (customEvent.detail?.pages && Array.isArray(customEvent.detail.pages) && customEvent.detail.pages.length > 0) {
        isCustomReaderRef.current = true;
        const initialPages = customEvent.detail.pages;
        setChapterPages(initialPages);
        setIsReaderOpen(true);

        // Resolve any history pages requiring durable, content-script-owned Blob URLs
        const historyPages = initialPages.filter((p) => p.jobId && (!p.translatedUrl || p.translatedUrl.startsWith('blob:chrome-extension:')));
        if (historyPages.length > 0) {
          try {
            const resolved = await Promise.all(
              historyPages.map(async (page) => {
                try {
                  const res = await chrome.runtime.sendMessage({
                    type: 'GET_JOB_IMAGE',
                    target: 'background',
                    source: 'content',
                    request: true,
                    payload: { jobId: page.jobId },
                  });
                  if (res?.status === 'success' && res.dataUrl) {
                    return { id: page.id, translatedUrl: createSafeBlobUrlFromData(res.dataUrl) };
                  }
                } catch {}
                return null;
              })
            );
            setChapterPages((current) =>
              current.map((page) => {
                const match = resolved.find((r) => r && r.id === page.id);
                return match ? { ...page, translatedUrl: match.translatedUrl } : page;
              })
            );
          } catch (err) {
            console.warn('[Content Script] Failed resolving history images:', err);
          }
        }
      } else {
        isCustomReaderRef.current = false;
        refreshChapterPages();
        setIsReaderOpen(true);
      }
    };
    document.addEventListener('lat-open-chapter-reader', handleOpenReader);
    return () => document.removeEventListener('lat-open-chapter-reader', handleOpenReader);
  }, [refreshChapterPages]);

  /**
   * Marks an image URL as no longer translating so its button leaves the spinner state.
   *
   * @param srcUrl - Original image URL whose pending job ended.
   * @returns Nothing.
   */
  const forgetPendingImage = useCallback((srcUrl: string): void => {
    setPendingImages((current) => {
      const ended = [...current.keys()].filter((url) => samePicture(url, srcUrl));
      if (ended.length === 0) return current;
      const next = new Map(current);
      for (const url of ended) next.delete(url);
      return next;
    });
  }, []);

  const rememberPendingImage = useCallback((srcUrl: string, target: MediaTarget): void => {
    setPendingImages((current) => {
      const existing = current.get(srcUrl);
      const overlayId = getOverlayId(target.surfaceElement);
      if (existing?.overlayId === overlayId && existing.sourceElement === target.sourceElement) return current;
      const next = new Map(current);
      next.set(srcUrl, { ...target, overlayId });
      return next;
    });
  }, []);

  const clearTranslatingUrl = useCallback((srcUrl: string): void => {
    setTranslatingUrls((current) => {
      const ended = [...current].filter((url) => samePicture(url, srcUrl));
      if (ended.length === 0) return current;
      const next = new Set(current);
      for (const url of ended) next.delete(url);
      return next;
    });
    forgetPendingImage(srcUrl);
  }, [forgetPendingImage]);

  /**
   * Sends an image to the background queue and keeps its overlay visible until completion.
   *
   * @param srcUrl - Original image URL to queue.
   * @param image - Optional DOM image for pinning Hover mode.
   * @returns Nothing.
   */
  const requestTranslation = (srcUrl: string, image?: OverlayImage): void => {
    if (!srcUrl || translatingUrlsRef.current.has(srcUrl) || activeObjectUrls.has(srcUrl)) return;

    const target = image ?? resolveTargetMedia(srcUrl);
    const overlayImage = image ?? (target ? { ...target, overlayId: getOverlayId(target.surfaceElement) } : undefined);
    const cachedRecord = translatedRegistry.get(srcUrl) ?? (isGalleryPicture(srcUrl) ? findFinishedTranslation(srcUrl) : undefined);
    // If translation was already completed in this session and cached in registry, but the host site
    // just loaded or refreshed the raw image (e.g. single-page reader navigated back), re-apply instantly!
    const targetEl = target?.sourceElement || target?.imgElement;
    if (
      cachedRecord &&
      cachedRecord.translatedUrl &&
      target &&
      targetEl &&
      targetEl.getAttribute('data-lat-translated') !== 'true'
    ) {
      console.log('[Content Script] Re-applying existing translation from memory for:', srcUrl);
      if (overlayImage) {
        setActiveImg(overlayImage);
        registerMediaTarget(overlayImage);
      }
      replaceImageWithTranslation(target, cachedRecord);
      return;
    }

    if (overlayImage) {
      setActiveImg(overlayImage);
      registerMediaTarget(overlayImage);
      rememberPendingImage(srcUrl, overlayImage);
    }
    // Lock queue-time document context: after SPA navigation the target may detach before completion.
    rememberChapterRequest(srcUrl, target);
    setTranslatingUrls((current) => new Set(current).add(srcUrl));
    console.log('[Content Script] Sending TRANSLATE_IMAGE to background:', srcUrl);

    try {
      if (!chrome.runtime?.id) {
        translatedRegistry.forget(srcUrl);
        clearTranslatingUrl(srcUrl);
        console.warn('[Content Script] Extension context invalidated. Please refresh the page.');
        return;
      }
      const strip = askWithNeighbours(target?.imgElement, srcUrl, autoTranslate, (url) => Boolean(findFinishedTranslation(url)));
      chrome.runtime.sendMessage({ type: 'TRANSLATE_IMAGE', url: srcUrl, ...inStrip(strip) }, (response) => {
        if (chrome.runtime.lastError || response?.status === 'error') {
          translatedRegistry.forget(srcUrl);
          clearTranslatingUrl(srcUrl);
          console.error('[Content Script] Message failed:', chrome.runtime.lastError?.message || response?.error);
        }
      });
    } catch (error) {
      translatedRegistry.forget(srcUrl);
      clearTranslatingUrl(srcUrl);
      console.warn('[Content Script] Chrome runtime call failed (extension reloaded/invalidated):', error);
    }
  };

  const captureQueueRef = useRef<Promise<void>>(Promise.resolve());

  const handleCropComplete = (selection: ViewportSelection) => {
    setIsSnipping(false);
    const requestId = Math.random().toString(36).substring(2, 11);
    // Screen-pinned window: keep the exact viewport location the user drew at.
    // Page scrolling must never move it (issue #1).
    setCrops((prev) => [...prev, {
      id: requestId,
      sourceKey: `lat-capture:${requestId}`,
      left: selection.left,
      top: selection.top,
      width: selection.width,
      height: selection.height,
      originalDataUrl: '',
      status: 'draft',
      showOriginal: false,
    }]);
  };

  const requestVisibleTabCapture = async (): Promise<string> => {
    const overlayRoot = document.getElementById('lat-global-overlay');
    overlayRoot?.classList.add('lat-capture-hidden');
    try {
      await waitForCleanFrames();
      return await new Promise<string>((resolve, reject) => {
        chrome.runtime.sendMessage(
          { target: 'background', source: 'content', request: true, type: 'CAPTURE_VISIBLE_TAB' },
          (response) => {
            if (chrome.runtime.lastError || response?.status !== 'success' || !response?.dataUrl) {
              reject(new Error(chrome.runtime.lastError?.message || response?.error || 'Failed to capture screen'));
              return;
            }
            resolve(response.dataUrl);
          }
        );
      });
    } finally {
      overlayRoot?.classList.remove('lat-capture-hidden');
    }
  };

  // Latest handleTranslateCrop, readable from stale closures: repeatLastScreenCrop
  // queues a translation for a crop added in the same tick, before a re-render
  // replaces the per-render handler whose `crops` snapshot lacks the new crop.
  const handleTranslateCropRef = useRef<(id: string) => void>(() => {});
  const handleTranslateCrop = (id: string) => {
    captureQueueRef.current = captureQueueRef.current.catch(() => undefined).then(async () => {
      const crop = crops.find((candidate) => candidate.id === id);
      if (!crop || (crop.status !== 'draft' && crop.status !== 'failed')) return;

      // The window is screen-pinned, so its stored viewport rectangle is
      // already the capture region; the crop must simply sit fully on screen.
      const selection: ViewportSelection = {
        left: crop.left,
        top: crop.top,
        width: crop.width,
        height: crop.height,
      };
      if (
        selection.left < 0 || selection.top < 0 ||
        selection.left + selection.width > window.innerWidth ||
        selection.top + selection.height > window.innerHeight
      ) {
        setCrops((prev) => prev.map((candidate) => candidate.id === id
          ? { ...candidate, status: 'failed', error: 'Move the whole frame onto the screen, then translate.' }
          : candidate));
        return;
      }
      saveLastCropSelection(selection);

      setCrops((prev) => prev.map((candidate) => candidate.id === id
        ? { ...candidate, status: 'capturing', originalDataUrl: '', translatedDataUrl: undefined, jobId: undefined, error: undefined, showOriginal: false }
        : candidate));

      try {
        const fullDataUrl = await requestVisibleTabCapture();
        const img = new Image();
        img.src = fullDataUrl;
        await new Promise<void>((resolve, reject) => {
          img.onload = () => resolve();
          img.onerror = () => reject(new Error('Failed to decode captured screen'));
        });

        const sourceRect = calculateCaptureSourceRect(
          selection,
          { width: window.innerWidth, height: window.innerHeight },
          img.naturalWidth,
          img.naturalHeight
        );
        const croppedDataUrl = await cropCapturedDataUrl(fullDataUrl, sourceRect);
        const safeOriginalBlob = createSafeBlobUrlFromData(croppedDataUrl);
        setCrops((prev) => prev.map((candidate) => candidate.id === id
          ? { ...candidate, originalDataUrl: safeOriginalBlob, status: 'translating' }
          : candidate));

        await new Promise<void>((resolve, reject) => {
          chrome.runtime.sendMessage(
            {
              target: 'background', source: 'content', request: true,
              type: 'TRANSLATE_CAPTURED_IMAGE',
              payload: { requestId: id, dataUrl: croppedDataUrl },
            },
            (response) => {
              if (chrome.runtime.lastError || response?.status === 'error') {
                reject(new Error(chrome.runtime.lastError?.message || response?.error || 'Failed to queue translation'));
              } else {
                resolve();
              }
            }
          );
        });
      } catch (error) {
        const raw = error instanceof Error ? error.message : String(error);
        console.error('[Content Script] Crop translation failed:', raw);
        setCrops((prev) => prev.map((candidate) => candidate.id === id
          ? { ...candidate, status: 'failed', error: formatCropTranslationError(raw) }
          : candidate));
      }
    });
  };
  handleTranslateCropRef.current = handleTranslateCrop;

  const handleGeometryChange = useCallback((id: string, bounds: { left: number; top: number; width: number; height: number }) => {
    setCrops((prev) => prev.map((candidate) => candidate.id === id
      ? { ...candidate, left: bounds.left, top: bounds.top, width: bounds.width, height: bounds.height }
      : candidate));
  }, []);

  const handleResetCrop = useCallback((id: string) => {
    setCrops((prev) => prev.map((candidate) => candidate.id === id
      ? { ...candidate, status: 'draft', originalDataUrl: '', translatedDataUrl: undefined, jobId: undefined, error: undefined, showOriginal: false }
      : candidate));
  }, []);

  const handleToggleOriginal = useCallback((id: string) => {
    setCrops((prev) =>
      prev.map((c) => (c.id === id ? { ...c, showOriginal: !c.showOriginal } : c))
    );
  }, []);

  const handleRemoveCrop = useCallback((id: string) => {
    setCrops((prev) => prev.filter((c) => c.id !== id));
  }, []);

  useEffect(() => {
    if (!isEnabled) return;

    const repeatLastScreenCrop = () => {
      const last = loadLastCropSelection();
      if (!last) return;
      const newId = `crop_${Date.now()}`;
      const newCrop: CropOverlayItem = {
        id: newId,
        sourceKey: `lat-capture:${newId}`,
        left: Math.max(0, Math.min(window.innerWidth - last.width, last.left)),
        top: Math.max(0, Math.min(window.innerHeight - last.height, last.top)),
        width: last.width,
        height: last.height,
        status: 'draft',
        originalDataUrl: '',
        showOriginal: false,
      };
      setCrops((prev) => [...prev, newCrop]);
      setTimeout(() => {
        // Read through the ref: the handler captured in this effect's closure
        // sees the pre-add `crops` snapshot and would miss the new crop.
        handleTranslateCropRef.current(newId);
      }, 50);
    };

    const actions: ReadingShortcutActions<MediaTarget> = {
      getContext: () => {
        const cursor = lastCursorPositionRef.current;
        const target = cursor ? resolveMediaTargetAtPoint(cursor.x, cursor.y, getActiveCustomSelector()) : null;
        return {
          enabled: isEnabled,
          busy: isSnipping || translatingUrlsRef.current.size > 0 ||
            crops.some((crop) => crop.status === 'capturing' || crop.status === 'translating'),
          target,
        };
      },
      hasTranslation: (target) => Boolean(translatedRegistry.get(target.srcUrl)),
      toggleOriginal: (target) => {
        const record = translatedRegistry.get(target.srcUrl);
        if (record) {
          const nextShowOriginal = !record.showOriginal;
          record.showOriginal = nextShowOriginal;
          toggleImageDisplay(target, nextShowOriginal, record);
        } else {
          toggleImageDisplay(target, true);
        }
      },
      translate: (target) => requestTranslation(target.srcUrl, {
        ...target,
        overlayId: getOverlayId(target.surfaceElement),
      }),
      startAreaSelection: () => setIsSnipping(true),
      repeatLastScreenCrop,
      openChapterReader: () => {
        refreshChapterPages();
        setIsReaderOpen(true);
      },
    };
    /**
     * Saves live pointer coordinates for shortcut targeting in both manual modes.
     * @param event - Pointer movement over the current document.
     * @returns Nothing.
     */
    const trackPointer = (event: MouseEvent): void => {
      lastCursorPositionRef.current = { x: event.clientX, y: event.clientY };
    };
    /**
     * Clears stale hover context when the pointer leaves the document.
     * @param event - Boundary event whose related target may be outside the document.
     * @returns Nothing.
     */
    const clearPointer = (event: MouseEvent): void => {
      if (!event.relatedTarget) lastCursorPositionRef.current = null;
    };
    /**
     * Dispatches a guarded original-image toggle from the page keyboard.
     * @param event - Keyboard event outside editable page controls.
     * @returns Nothing.
     */
    const onKeydown = (event: KeyboardEvent): void => {
      handleReadingKeydown(event, actions);
    };
    const onKeyup = (event: KeyboardEvent): void => {
      handleReadingKeyup(event, actions);
    };
    /**
     * Routes browser commands without retaining an asynchronous response channel.
     * @param message - Runtime command forwarded by background.
     * @returns Nothing.
     */
    const onCommand = (message: unknown): void => {
      handleReadingCommand(message, actions);
    };
    document.addEventListener('mousemove', trackPointer, { passive: true });
    document.addEventListener('mouseout', clearPointer, { passive: true });
    document.addEventListener('keydown', onKeydown);
    document.addEventListener('keyup', onKeyup);
    chrome.runtime.onMessage.addListener(onCommand);
    return () => {
      document.removeEventListener('mousemove', trackPointer);
      document.removeEventListener('mouseout', clearPointer);
      document.removeEventListener('keydown', onKeydown);
      document.removeEventListener('keyup', onKeyup);
      chrome.runtime.onMessage.removeListener(onCommand);
    };
  }, [isEnabled, isSnipping, crops, refreshChapterPages]);

  // Load user settings and react to popup updates.
  useEffect(() => {
    const applyState = (state: PopupState) => {
      cachedSiteRules = state.siteRules || [];
      siteRulesRef.current = state.siteRules || [];
      const currentHost = window.location.hostname;
      const disabled = isDomainDisabled(currentHost, state.disabledDomains);
      setIsEnabled((state.isExtensionEnabled ?? true) && !disabled);
      setMode(state.manualMode || 'hover');
      setAutoTranslate(state.isAuto || false);
    };

    const loadSettings = () => {
      chrome.storage.local.get(STORAGE_KEYS.POPUP_STATE, (data) => {
        const state = data[STORAGE_KEYS.POPUP_STATE] as PopupState | undefined;
        if (state) applyState(state);
      });
    };
    loadSettings();
    const handleStorageChange = (changes: { [key: string]: chrome.storage.StorageChange }, area: string) => {
      if (area !== 'local' || !changes[STORAGE_KEYS.POPUP_STATE]?.newValue) return;
      const state = changes[STORAGE_KEYS.POPUP_STATE].newValue as PopupState;
      applyState(state);
    };
    chrome.storage.onChanged.addListener(handleStorageChange);
    return () => chrome.storage.onChanged.removeListener(handleStorageChange);
  }, []);

  // Remove every manual control immediately when the extension is disabled.
  useEffect(() => {
    if (isEnabled) return;
    setActiveImg(null);
    setConsistentImages([]);
    setTranslatingUrls(new Set());
    setPendingImages(new Map());
  }, [isEnabled]);

  // Receive terminal job events, restore the image, and allow Hover mode to disappear again.
  useEffect(() => {
    const handleMessage = (message: any) => {
      if (message.type === 'START_AREA_SELECTION') return;

      if (message.type === 'CAPTURE_TRANSLATED' && message.payload) {
        const { requestId, bakedBase64, jobId } = message.payload;
        setCrops((prev) =>
          prev.map((c) =>
            c.id === requestId
              ? {
                  ...c,
                  status: 'completed',
                  translatedDataUrl: createSafeBlobUrlFromData(bakedBase64),
                  jobId,
                }
              : c
          )
        );
        return;
      }

      if (message.type === 'CAPTURE_TRANSLATION_ERROR' && message.payload) {
        const { requestId, error } = message.payload;
        if (error) console.error('[Content Script] Crop translation failed:', error);
        setCrops((prev) =>
          prev.map((c) =>
            c.id === requestId
              ? { ...c, status: 'failed', error: formatCropTranslationError(error) }
              : c
          )
        );
        return;
      }

      if (!message.payload || (message.type !== 'IMAGE_TRANSLATED' && message.type !== 'TRANSLATION_ERROR')) return;

      const { originalUrl, bakedBase64, jobId } = message.payload;
      clearTranslatingUrl(originalUrl);

      if (message.type !== 'IMAGE_TRANSLATED' || !bakedBase64) {
        translatedRegistry.forget(originalUrl);
        setChapterPages((prev) =>
          prev.map((page) =>
            samePicture(page.url, originalUrl) ? { ...page, status: 'error' as const } : page
          )
        );
        return;
      }
      console.log(`[Content Script] Received translated image for: ${originalUrl}`);
      const target = resolveTargetMedia(originalUrl);
      // Archive completed translation before requiring a DOM target; detached pages still enter the registry.
      // A gallery is read page after page in one tab: its earlier pages make room (the history still has them).
      const size = estimateDataUrlBytes(bakedBase64);
      if (isGalleryPicture(originalUrl) && translatedRegistry.isLimitReached(size)) {
        const inUse = new Set(Array.from(document.images, (picture) => picture.src));
        translatedRegistry.makeRoom(size, (old) => isGalleryPicture(old.originalUrl) && !inUse.has(old.translatedUrl));
      }
      const record = translatedRegistry.complete(originalUrl, bakedBase64, jobId, target ?? undefined);

      if (!record) {
        if (translatedRegistry.isLimitReached()) {
          console.warn(`[Content Script] Result not retained: session image limit reached for: ${originalUrl}`);
          setChapterPages((prev) => {
            const next = prev.map((page) =>
              samePicture(page.url, originalUrl)
                ? {
                    ...page,
                    status: 'error' as const,
                  }
                : page
            );
            if (next.every((p) => p.isTranslated || p.status === 'error')) {
              setIsTranslatingChapter(false);
            }
            return next;
          });
        }
        return;
      }

      // Reactively update chapter reader modal pages with the new translated image!
      setChapterPages((prev) => {
        const next = prev.map((page) =>
          samePicture(page.url, originalUrl)
            ? {
                ...page,
                isTranslated: true,
                translatedUrl: record.translatedUrl,
                status: 'completed' as const,
              }
            : page
        );
        if (next.every((p) => p.isTranslated || p.status === 'error')) {
          setIsTranslatingChapter(false);
        }
        return next;
      });

      // Late results belong to the queued chapter, never a same-URL image in the new SPA chapter.
      // Readers that change the address with every page do show the very picture that was queued.
      if (!target || (record.sourcePage !== currentSourcePage() && !samePicture(target.srcUrl, originalUrl))) {
        // Every page translated in advance ends here (planGallery), so this is no warning: Chrome lists those as errors.
        console.log(`[Content Script] Translated page kept until it is on screen: ${originalUrl}`);
        return;
      }

      replaceImageWithTranslation(target, record);
    };

    chrome.runtime.onMessage.addListener(handleMessage);
    return () => chrome.runtime.onMessage.removeListener(handleMessage);
  }, []);

  // Native variant (speed): the graphics card slows down while the reader reads and needs 0.3 s to come back. Turning a
  // page starts with the mouse, a key or a scroll; pointing at a picture and pictures being added announce one as well.
  useEffect(() => {
    if (!isEnabled || !NATIVE_ENGINE) return;
    let last = 0;
    const wake = (): void => {
      const now = performance.now();
      if (now - last < NATIVE_WAKE_INTERVAL_MS || document.visibilityState !== 'visible') return;
      last = now;
      try {
        chrome.runtime.sendMessage({ type: 'NATIVE_WAKE' }, () => void chrome.runtime.lastError);
      } catch {
        // Extension context invalidated.
      }
    };
    const isPage = (node: EventTarget | null): boolean =>
      (node instanceof HTMLImageElement || node instanceof HTMLCanvasElement) && node.clientWidth >= 200 && node.clientHeight >= 200;
    const onPointer = (event: PointerEvent): void => { if (isPage(event.target)) wake(); };
    const added = new MutationObserver((mutations) => {
      for (const mutation of mutations) {
        for (const node of mutation.addedNodes) {
          if (node instanceof HTMLImageElement || (node instanceof Element && node.querySelector('img'))) return wake();
        }
      }
    });
    // Mouse and keys count only on a page that shows large pictures: elsewhere the card would be woken for nothing.
    let lastLook = 0;
    const onReading = (): void => {
      const now = performance.now();
      if (now - lastLook < 200) return;
      lastLook = now;
      if (Array.from(document.images).some((img) => img.clientWidth >= 300 && img.clientHeight >= 400)) wake();
    };
    const reading = ['pointermove', 'pointerdown', 'keydown', 'wheel', 'touchstart'] as const;
    for (const type of reading) window.addEventListener(type, onReading, { passive: true, capture: true });
    window.addEventListener('scroll', onReading, { passive: true, capture: true });
    window.addEventListener('pointerover', onPointer, { passive: true });
    added.observe(document.body, { childList: true, subtree: true });
    if (document.images.length > 0) wake();
    return () => {
      for (const type of reading) window.removeEventListener(type, onReading, { capture: true });
      window.removeEventListener('scroll', onReading, { capture: true });
      window.removeEventListener('pointerover', onPointer);
      added.disconnect();
    };
  }, [isEnabled]);

  // Automatic mode observes images entering the viewport, plus the next screens (Koharu surgery:
  // AUTO_TRANSLATE_LOOKAHEAD), so a page is usually translated before the reader reaches it.
  // Queue capacity remains owned by background.
  useEffect(() => {
    if (!isEnabled || !autoTranslate) return;

    // The first image accepted for translation also loads the remaining models while it is
    // downloaded and read (pages without such images load nothing).
    let warmRequested = false;
    const requestWarmPipeline = (): void => {
      if (warmRequested) return;
      warmRequested = true;
      try {
        chrome.runtime.sendMessage({ type: 'WARM_PIPELINE' }, () => void chrome.runtime.lastError);
      } catch {
        // Extension context invalidated (reloaded extension): nothing to warm.
      }
    };

    const queuedUrls: Set<string> = new PictureSet();
    const translatedSources = new WeakSet<Element>();
    const retryScheduler = createAutoTranslateRetryScheduler();
    const targetsBySurface = new WeakMap<HTMLElement, MediaTarget>();
    /** Pages within reach of the reader (AUTO_TRANSLATE_LOOKAHEAD), and how urgent each of them is. */
    const nearPages = new Map<Element, MediaTarget>();
    let urgency = new Map<string, number>();
    let lastOrder = '';
    /** Pages the full queue refused, by address. */
    const waitingTargets = new Map<string, MediaTarget>();
    const observedMutationRoots = new WeakSet<Node>();
    let rescanTimeoutId: number | null = null;
    let flushTimeoutId: number | null = null;
    // Pending incremental scan work gathered from MutationObserver batches. Unlike a full
    // document rescan, each flush only touches the subtrees that actually changed.
    const pendingAddedRoots = new Set<Element>();
    const pendingStyleTargets = new Set<Element>();

    /**
     * Sends one auto-translate request and owns its retry policy.
     *
     * Queue-capacity rejections are retried on a bounded backoff while the URL stays locked,
     * so a full queue cannot turn into a scroll-driven retry storm. Every other failure
     * releases the URL and stops: the hover control already shows a retry affordance, and
     * auto mode must not launch a second paid inference on its own.
     *
     * @param target - Media target being translated.
     * @param srcUrl - Image URL, already locked in `queuedUrls`.
     * @returns Nothing.
     */
    const dispatchAutoTranslate = (target: MediaTarget, srcUrl: string, priority?: number): void => {
      // Auto-translate uses the same per-image pending controls as a manual click. Without
      // this, scrolling queued pages had no visible spinner and looked ignored.
      if (target.surfaceElement.getBoundingClientRect().width > 0) rememberPendingImage(srcUrl, target);
      setTranslatingUrls((current) => new Set(current).add(srcUrl));
      const onScreen = distanceToScreen(target.surfaceElement) === 0;
      const rank = priority ?? urgency.get(srcUrl) ?? (onScreen ? Date.now() : undefined);
      const strip = askWithNeighbours(target.imgElement, srcUrl, true, (url) => Boolean(findFinishedTranslation(url)));
      chrome.runtime.sendMessage({ type: 'TRANSLATE_IMAGE', url: srcUrl, ...inStrip(strip), ...(rank ? { priority: rank } : {}), ...(onScreen ? { onScreen } : {}) }, (response) => {
        const failure = chrome.runtime.lastError?.message
          || (response?.status === 'error' ? response.error : undefined);
        if (!failure) {
          retryScheduler.settle(srcUrl);
          waitingTargets.delete(srcUrl);
          return;
        }

        translatedRegistry.forget(srcUrl);
        setTranslatingUrls((current) => {
          if (!current.has(srcUrl)) return current;
          const next = new Set(current);
          next.delete(srcUrl);
          return next;
        });

        if (isQueueFullError(failure)
          && retryScheduler.schedule(srcUrl, () => dispatchAutoTranslate(target, srcUrl))) {
          waitingTargets.set(srcUrl, target);
          // Keep the URL locked through the backoff: another observer event must not start
          // a second request while one retry is already pending.
          console.log('[Content Script] Auto-Translate retry scheduled after queue rejection:', srcUrl);
          return;
        }

        queuedUrls.delete(srcUrl);
        forgetPendingImage(srcUrl);
        console.error('[Content Script] Auto-Translate message failed:', failure);
      });
    };

    const queueVisibleImage = (target: MediaTarget, priority?: number) => {
      const { srcUrl } = target;
      if (target.kind === 'canvas' ? !isPageCanvas(target.sourceElement) : hasCanvasPages()) return;
      if (isThumbnail(target.surfaceElement)) return;
      // The chapter reader shows finished pages in images of its own: those are results, not pages to translate.
      if (activeObjectUrls.has(srcUrl)) return;
      // Previews and covers are too small to read; the pages they stand for are translated when they are read.
      if (isGalleryPreview(target.imgElement?.currentSrc || target.imgElement?.src || srcUrl)) return;
      // A reader that goes back shows the original again, often in a new element: put the finished page back.
      const finished = isTargetAlreadyTranslated(target) ? undefined : findFinishedTranslation(srcUrl);
      if (finished) {
        if (!finished.showOriginal) {
          registerMediaTarget(target);
          replaceImageWithTranslation(target, finished);
        }
        return;
      }
      if (!shouldQueueAutoTranslateTarget(target, {
        translatedElements: translatedSources,
        queuedUrls,
        retryPending: retryScheduler.hasPending(srcUrl),
      })) return;
      requestWarmPipeline();
      const onSite = isInChapterReader(target.surfaceElement) ? resolveTargetMedia(srcUrl) ?? target : target;
      if (!isInChapterReader(onSite.surfaceElement)) registerMediaTarget(onSite);
      // Lock queue-time position before auto-translate fires; the reader may navigate before completion.
      rememberChapterRequest(srcUrl, onSite);
      queuedUrls.add(srcUrl);
      console.log('[Content Script] Auto-Translating visible image:', srcUrl);
      dispatchAutoTranslate(target, srcUrl, priority);
    };

    /**
     * The page on screen is translated first, then the ones to come, and the ones already passed last. Switched on in the
     * middle of a chapter, the pages behind the reader used to run before the next ones, which then came too late.
     */
    const orderQueue = (): void => {
      const near = inReadingOrder(nearPages.values()).map(({ srcUrl }) => srcUrl);
      const order = near.join('\n');
      if (order === lastOrder) return;
      lastOrder = order;
      // All of them together: a newcomer with a number of its own time would pass the ones that wait since before.
      const at = Date.now();
      urgency = new Map(near.map((url, index) => [url, at - index]));
      const urls = near.filter((url) => queuedUrls.has(url) && !findFinishedTranslation(url));
      if (urls.length === 0) return;
      try {
        chrome.runtime.sendMessage({ type: 'PRIORITIZE_IMAGES', urls, priorities: urls.map((url) => urgency.get(url)) }, () => void chrome.runtime.lastError);
      } catch {
        // Extension context invalidated.
      }
    };

    // Pages after the visible ones, translated while the reader reads (AHEAD_PAGES > 0).
    const knownPages = new Map<HTMLElement, MediaTarget>();
    let planTimeoutId: number | null = null;
    let lastPlan = '';
    const planAhead = (): void => {
      if (AHEAD_PAGES === 0 || planTimeoutId !== null) return;
      planTimeoutId = window.setTimeout(() => {
        planTimeoutId = null;
        for (const surface of knownPages.keys()) if (!surface.isConnected) knownPages.delete(surface);
        const { visible, ahead } = planPagesAhead(knownPages.values(), AHEAD_PAGES);
        const pages = [...visible, ...ahead];
        const urls = pages.map((page) => page.srcUrl);
        const plan = urls.join('\n');
        if (plan === lastPlan) return;
        lastPlan = plan;
        const waiting = urls.filter((url) => queuedUrls.has(url));
        const now = Date.now();
        pages.forEach((page, index) => queueVisibleImage(page, now - index));
        if (waiting.length === 0) return;
        try {
          chrome.runtime.sendMessage({ type: 'PRIORITIZE_IMAGES', urls, priorities: urls.map((_, index) => now - index) }, () => void chrome.runtime.lastError);
        } catch {
          // Extension context invalidated.
        }
      }, AHEAD_PLAN_DELAY_MS);
    };

    /**
     * Galleries show one page at a time, so the next ones are not in the document: they come from the site's page list.
     * The page being read is the last one on screen in the chapter reader, otherwise the one in the address.
     */
    let lastGalleryPlan = '';
    /** Pages asked for in advance: a failure there must not keep the page from being translated when it is read. */
    const inAdvance: Set<string> = new PictureSet();
    let galleryPlanTimeoutId: number | null = null;
    const planGallery = (): void => {
      if (galleryPlanTimeoutId !== null || !galleryAddress(window.location.href)) return;
      galleryPlanTimeoutId = window.setTimeout(() => {
        galleryPlanTimeoutId = null;
        const address = galleryAddress(window.location.href);
        const gallery = currentGallery(window.location.href, planGallery);
        if (!address || !gallery || listeners.signal.aborted) return;
        let current = address.page;
        for (const page of document.querySelectorAll('.lat-reader-modal [data-reader-page]')) {
          const { top, bottom } = page.getBoundingClientRect();
          if (bottom > 0 && top < window.innerHeight) current = Number(page.getAttribute('data-reader-page'));
        }
        const plan = `${gallery.id}/${current}`;
        if (plan === lastGalleryPlan) return;
        lastGalleryPlan = plan;
        const now = Date.now();
        const next = gallery.pages.filter(({ number }) => number > current).slice(0, Math.max(AHEAD_PAGES, GALLERY_AHEAD_PAGES));
        const wanted = [...gallery.pages.filter(({ number }) => number === current), ...next].map(({ url }) => url);
        next.forEach(({ url }, index) => {
          if (queuedUrls.has(url) || findFinishedTranslation(url)) return;
          requestWarmPipeline();
          rememberChapterRequest(url, null);
          queuedUrls.add(url);
          inAdvance.add(url);
          chrome.runtime.sendMessage({ type: 'TRANSLATE_IMAGE', url, priority: now - 1 - index }, (response) => {
            if (!chrome.runtime.lastError && response?.status !== 'error') return;
            // Not translated in advance; it gets its turn when it is on screen or when the plan changes.
            translatedRegistry.forget(url);
            queuedUrls.delete(url);
            inAdvance.delete(url);
          });
        });
        try {
          chrome.runtime.sendMessage({ type: 'PRIORITIZE_IMAGES', urls: wanted, priorities: wanted.map((_, index) => now - index) }, () => void chrome.runtime.lastError);
        } catch {
          // Extension context invalidated.
        }
      }, AHEAD_PLAN_DELAY_MS);
    };

    const onAdvanceFailure = (message: any): void => {
      const url = message?.type === 'TRANSLATION_ERROR' ? message.payload?.originalUrl : undefined;
      if (typeof url !== 'string' || !inAdvance.delete(url)) return;
      queuedUrls.delete(url);
      const target = resolveTargetMedia(url); // the reader may be looking at it already
      if (target) queueVisibleImage(target);
    };
    chrome.runtime.onMessage.addListener(onAdvanceFailure);

    /** A finished page leaves room in the queue: the most urgent one that was refused takes it, instead of waiting seconds. */
    const onRoomInQueue = (message: any): void => {
      if (message?.type !== 'IMAGE_TRANSLATED' && (message?.type !== 'TRANSLATION_ERROR' || isQueueFullError(message.payload?.error))) return;
      orderQueue();
      const next = retryScheduler.pendingUrls()
        .map((url) => ({ url, urgency: urgency.get(url) ?? 0, distance: distanceToScreen(waitingTargets.get(url)?.surfaceElement) }))
        .sort((a, b) => b.urgency - a.urgency || a.distance - b.distance)[0];
      if (next) retryScheduler.runNow(next.url);
    };
    chrome.runtime.onMessage.addListener(onRoomInQueue);

    /** Pages that lost their place in the queue: like refused ones they wait for room, or until the reader comes back to them. */
    const onPutOff = (message: any): void => {
      if (message?.type !== 'PAGES_PUT_OFF' || !Array.isArray(message.urls)) return;
      for (const url of message.urls as string[]) {
        translatedRegistry.forget(url);
        const target = [...nearPages.values()].find(({ srcUrl }) => srcUrl === url);
        if (target && retryScheduler.schedule(url, () => dispatchAutoTranslate(target, url))) {
          waitingTargets.set(url, target);
          continue;
        }
        queuedUrls.delete(url);
        forgetPendingImage(url);
      }
      setTranslatingUrls((current) => new Set([...current].filter((url) => !message.urls.includes(url))));
    };
    chrome.runtime.onMessage.addListener(onPutOff);

    const intersectionObserver = new IntersectionObserver((entries) => {
      const arrived = new Set<Element>();
      for (const { target: surface, isIntersecting } of entries) {
        const target = targetsBySurface.get(surface as HTMLElement);
        if (isIntersecting && target) {
          nearPages.set(surface, target);
          arrived.add(surface);
        } else nearPages.delete(surface);
      }
      orderQueue();
      // The most urgent first: the queue takes only a few.
      for (const target of inReadingOrder(nearPages.values())) if (arrived.has(target.surfaceElement)) queueVisibleImage(target);
      // Readers that turn pages sideways cut them off at their own frame: scrollMargin looks past it.
    }, { rootMargin: AUTO_TRANSLATE_LOOKAHEAD, scrollMargin: AUTO_TRANSLATE_LOOKAHEAD } as IntersectionObserverInit);

    // An image queued ahead that comes on screen runs next, before other look-ahead pages.
    const visibilityObserver = new IntersectionObserver((entries) => {
      planAhead();
      planGallery();
      for (const entry of entries) {
        const target = targetsBySurface.get(entry.target as HTMLElement);
        if (entry.isIntersecting && target) nearPages.set(entry.target, target);
      }
      orderQueue();
      for (const entry of entries) {
        const target = targetsBySurface.get(entry.target as HTMLElement);
        if (!entry.isIntersecting || !target) continue;
        if (retryScheduler.hasPending(target.srcUrl)) retryScheduler.runNow(target.srcUrl);
        else queueVisibleImage(target); // put off, or refused too often, while it was out of sight
      }
    });

    const observeTarget = (target: MediaTarget): void => {
      if (isTargetAlreadyTranslated(target)) return;
      const known = targetsBySurface.get(target.surfaceElement);
      if (known?.srcUrl === target.srcUrl && known.sourceElement === target.sourceElement && !findFinishedTranslation(target.srcUrl)) return;
      if (known) {
        // The reader shows another page in the same element: observing it anew reports where it is.
        intersectionObserver.unobserve(target.surfaceElement);
        visibilityObserver.unobserve(target.surfaceElement);
      }
      targetsBySurface.set(target.surfaceElement, target);
      if (AHEAD_PAGES > 0) knownPages.set(target.surfaceElement, target);
      intersectionObserver.observe(target.surfaceElement);
      visibilityObserver.observe(target.surfaceElement);
    };

    /**
     * Registers shadow roots nested inside an inserted subtree for mutation observation.
     * Light-DOM nodes are already covered by the body observer's `subtree: true`; only
     * shadow roots fall outside it and need explicit attachment.
     *
     * @param root - Inserted subtree whose nested shadow roots should be observed.
     * @returns Nothing.
     */
    const observeShadowRootsWithin = (root: Element): void => {
      for (const subRoot of collectQueryRoots(root)) {
        if (subRoot === root || subRoot === document || observedMutationRoots.has(subRoot)) continue;
        observedMutationRoots.add(subRoot);
        subRoot.addEventListener('load', onPictureLoad, { capture: true, signal: listeners.signal });
        mutationObserver.observe(subRoot, { childList: true, subtree: true, attributes: true, attributeFilter: ['src', 'srcset', 'style', 'href'] });
      }
    };

    /**
     * Processes one incremental scan batch. Added subtrees are scanned locally (node
     * itself plus descendants) and style mutations are checked against the mutated
     * element only, so flush cost stays proportional to changed content rather than
     * document size.
     *
     * @returns Nothing.
     */
    const flushPendingMutations = (): void => {
      flushTimeoutId = null;
      planGallery();
      // Dropping the batch here would lose a picture the page added while another one was being replaced.
      if (isSelfMutating) return scheduleFlush();
      // Excess entries beyond the cap are dropped: bursts larger than this arrive with
      // the elements still streaming in, and the next flush picks up stable content.
      const addedRoots = Array.from(pendingAddedRoots).slice(0, MAX_MUTATION_BATCH_ROOTS);
      pendingAddedRoots.clear();
      const styleTargets = Array.from(pendingStyleTargets).slice(0, MAX_MUTATION_BATCH_ROOTS);
      pendingStyleTargets.clear();

      for (const element of addedRoots) {
        if (isSelfMutating) return;
        const found = discoverAddedMediaTargets(element, getActiveCustomSelector());
        for (const target of found) observeTarget(target);
        if (AHEAD_PAGES > 0 && found.length === 0 && element instanceof HTMLImageElement) {
          const hidden = createHiddenPageTarget(element);
          if (hidden) observeTarget(hidden);
        }
        observeShadowRootsWithin(element);
      }
      for (const element of styleTargets) {
        if (isSelfMutating) return;
        const target = createStyleRevealedTarget(element);
        if (target) observeTarget(target);
      }
    };

    /**
     * Schedules a flush without resetting a pending deadline, so continuous mutation
     * storms (animations, virtualized feeds) cannot postpone incremental scans forever.
     *
     * @returns Nothing.
     */
    let flushAt = 0;
    const scheduleFlush = (delay = IMAGE_SCAN_DEBOUNCE_MS): void => {
      const at = performance.now() + delay;
      if (flushTimeoutId !== null) {
        if (at >= flushAt) return;
        window.clearTimeout(flushTimeoutId);
      }
      flushAt = at;
      flushTimeoutId = window.setTimeout(flushPendingMutations, delay);
    };

    /**
     * A picture without declared dimensions has no size until it has loaded, so the scan that follows its insertion
     * rejects it, and nothing looked at it again: pictures that took longer than the scan delay were never translated.
     * `load` does not bubble but can be captured. It also is the earliest moment a picture can be translated.
     */
    const listeners = new AbortController();
    const onPictureLoad = (event: Event): void => {
      const picture = event.target;
      if (!(picture instanceof HTMLImageElement) || showsOwnPicture(picture)) return;
      pendingAddedRoots.add(picture);
      scheduleFlush(IMAGE_LOAD_SCAN_DELAY_MS);
    };

    const observeImages = () => {
      for (const target of discoverMediaTargets(document, getActiveCustomSelector())) {
        observeTarget(target);
      }
      for (const root of collectQueryRoots(document)) {
        if (root === document || observedMutationRoots.has(root)) continue;
        observedMutationRoots.add(root);
        root.addEventListener('load', onPictureLoad, { capture: true, signal: listeners.signal });
        mutationObserver.observe(root, { childList: true, subtree: true, attributes: true, attributeFilter: ['src', 'srcset', 'style', 'href'] });
      }
    };

    const scheduleObserve = () => {
      // Non-resetting: a pending full rescan keeps its deadline even while mutations keep
      // arriving, bounding worst-case rescan latency to one debounce interval.
      if (rescanTimeoutId !== null) return;
      rescanTimeoutId = window.setTimeout(() => {
        rescanTimeoutId = null;
        observeImages();
      }, IMAGE_SCAN_DEBOUNCE_MS);
    };

    const mutationObserver = new MutationObserver((mutations) => {
      if (isSelfMutating) {
        // The site may have changed pages in the same moment: look again once the replacement is over.
        const foreign = mutations.some(({ type, target, addedNodes }) => (type === 'childList'
          ? Array.from(addedNodes).some((node) => node instanceof Element && !node.closest('[id^="lat"], [class^="lat"]'))
          : target instanceof Element && target.getAttribute('data-lat-translated') !== 'true'));
        if (foreign) scheduleObserve();
        return;
      }
      let isReady = false;
      const isReadyPage = (picture: Element): boolean => picture instanceof HTMLImageElement
        && isGalleryPicture(picture.src) && findFinishedTranslation(picture.src) !== undefined;
      for (const mutation of mutations) {
        if (mutation.type === 'attributes') {
          const target = mutation.target;
          if (mutation.attributeName === 'src' && target instanceof Element) isReady ||= isReadyPage(target);
          if (target instanceof HTMLImageElement && mutation.attributeName === 'src') {
            // Only pictures made here count as translated: sites show their own blob: pages, in elements they reuse
            // (whose markers are still those of the page before at this moment).
            if (showsOwnPicture(target)) translatedSources.add(target);
            else translatedSources.delete(target);
          }
          if (target instanceof Element) {
            if (mutation.attributeName === 'style') pendingStyleTargets.add(target);
            else pendingAddedRoots.add(target);
          }
        } else {
          for (const node of mutation.addedNodes) {
            if (!(node instanceof Element)) continue;
            pendingAddedRoots.add(node);
            if (galleryAddress(window.location.href)) isReady ||= [node, ...node.querySelectorAll('img')].some(isReadyPage);
          }
        }
      }
      scheduleFlush(isReady ? 0 : undefined); // a page translated in advance is shown at once
    });

    // Nothing tells that a canvas was drawn on, or that it shows another page now.
    const canvasTimer = window.setInterval(() => {
      if (document.visibilityState !== 'visible') return;
      for (const canvas of document.querySelectorAll('canvas')) if (isPageCanvas(canvas) && hasNewPage(canvas)) pendingAddedRoots.add(canvas);
      if (pendingAddedRoots.size > 0) scheduleFlush();
    }, CANVAS_CHECK_INTERVAL_MS);

    observeImages();
    planGallery();
    mutationObserver.observe(document.body, { childList: true, subtree: true, attributes: true, attributeFilter: ['src', 'srcset', 'style', 'href'] });
    window.addEventListener('resize', scheduleObserve, { passive: true });
    document.addEventListener('load', onPictureLoad, { capture: true, signal: listeners.signal });

    return () => {
      listeners.abort();
      window.clearInterval(canvasTimer);
      mutationObserver.disconnect();
      intersectionObserver.disconnect();
      visibilityObserver.disconnect();
      retryScheduler.dispose();
      window.removeEventListener('resize', scheduleObserve);
      if (rescanTimeoutId !== null) window.clearTimeout(rescanTimeoutId);
      if (flushTimeoutId !== null) window.clearTimeout(flushTimeoutId);
      if (planTimeoutId !== null) window.clearTimeout(planTimeoutId);
      if (galleryPlanTimeoutId !== null) window.clearTimeout(galleryPlanTimeoutId);
      try {
        chrome.runtime.onMessage.removeListener(onAdvanceFailure);
        chrome.runtime.onMessage.removeListener(onRoomInQueue);
        chrome.runtime.onMessage.removeListener(onPutOff);
      } catch {
        // Extension context invalidated.
      }
    };
  }, [isEnabled, autoTranslate, rememberPendingImage, forgetPendingImage]);

  // Persistent mode creates a manual button for every valid image.
  useEffect(() => {
    if (!isEnabled || mode !== 'persistent') {
      setConsistentImages([]);
      return;
    }

    const observedMutationRoots = new WeakSet<Node>();
    let timeoutId: number | null = null;
    const updateImages = () => {
      setConsistentImages(discoverMediaTargets(document, getActiveCustomSelector())
        .map((target) => ({ ...target, overlayId: getOverlayId(target.surfaceElement) })));
      for (const root of collectQueryRoots(document)) {
        if (root === document || observedMutationRoots.has(root)) continue;
        observedMutationRoots.add(root);
        root.addEventListener('load', onLoad, { capture: true, signal: listeners.signal });
        observer.observe(root, { childList: true, subtree: true, attributes: true, attributeFilter: ['src', 'srcset', 'style', 'href'] });
      }
    };
    const scheduleUpdate = () => {
      // Non-resetting: a pending refresh keeps its deadline so streaming feeds cannot
      // postpone persistent-mode button creation indefinitely.
      if (timeoutId !== null) return;
      timeoutId = window.setTimeout(() => {
        timeoutId = null;
        updateImages();
      }, IMAGE_SCAN_DEBOUNCE_MS);
    };
    const observer = new MutationObserver(scheduleUpdate);
    // A picture without declared dimensions has a size, and so can carry a button, only once it has loaded.
    const listeners = new AbortController();
    const onLoad = (event: Event): void => { if (event.target instanceof HTMLImageElement) scheduleUpdate(); };
    document.addEventListener('load', onLoad, { capture: true, signal: listeners.signal });

    updateImages();
    observer.observe(document.body, { childList: true, subtree: true, attributes: true, attributeFilter: ['src'] });
    window.addEventListener('resize', scheduleUpdate, { passive: true });
    return () => {
      listeners.abort();
      observer.disconnect();
      window.removeEventListener('resize', scheduleUpdate);
      if (timeoutId !== null) window.clearTimeout(timeoutId);
    };
  }, [isEnabled, mode]);

  // Hover mode retains its normal fade behavior, except a queued translation remains pinned.
  useEffect(() => {
    if (!isEnabled || mode !== 'hover') {
      setActiveImg(null);
      return;
    }

    let hideTimeoutId: number | null = null;
    const cancelHide = () => {
      if (hideTimeoutId !== null) {
        window.clearTimeout(hideTimeoutId);
        hideTimeoutId = null;
      }
    };
    const scheduleHide = () => {
      // Pending jobs keep their own pinned control in `overlayImages`, so a hovered control
      // with no local job may hide even while another image is translating.
      if (hideTimeoutId === null) {
        hideTimeoutId = window.setTimeout(() => {
          hideTimeoutId = null;
          // WORKAROUND: [Event-ordering lottery on fast cursor exits] -> whether the button
          // hides depends on which coalesced mouseover/mouseout/mousemove events Chrome
          // delivers, not on where the cursor actually is (fast exits can skip the re-show,
          // edge-crossing oscillations can cancel the hide, and rapid moves coalesce so the
          // last delivered mousemove position is stale at the surface edge). Decide from the
          // UA's own :hover chain instead — Chromium recomputes it after every move and
          // scroll regardless of event delivery. Its recomputation can also LAG a burst of
          // coalesced moves (stale true at fire time), so a "still hovered" verdict
          // re-schedules the check instead of keeping the button indefinitely: the state
          // settles within a frame or two and the next poll hides.
          const surface = activeImgRef.current?.surfaceElement;
          let surfaceHovered = false;
          try {
            surfaceHovered = surface ? (surface.matches(':hover') || surface.querySelector(':hover') !== null) : false;
          } catch {
            // :hover unsupported in this environment — fall back to the last cursor
            // position against the surface rect (strict bounds, no tolerance).
            const cursor = lastCursorPositionRef.current;
            if (cursor && surface) {
              const rect = surface.getBoundingClientRect();
              surfaceHovered = cursor.x >= rect.left && cursor.x <= rect.right && cursor.y >= rect.top && cursor.y <= rect.bottom;
            }
          }
          if (surfaceHovered) {
            scheduleHide();
            return;
          }
          setActiveImg(null);
        }, HOVER_LEAVE_DELAY_MS);
      }
    };
    let hoverRafId: number | null = null;
    let pendingHoverEvent: MouseEvent | null = null;

    const cancelHoverRaf = () => {
      if (hoverRafId !== null) {
        if (typeof cancelAnimationFrame === 'function') {
          cancelAnimationFrame(hoverRafId);
        } else {
          window.clearTimeout(hoverRafId);
        }
        hoverRafId = null;
      }
      pendingHoverEvent = null;
    };

    const handleMouseOver = (event: MouseEvent) => {
      lastCursorPositionRef.current = { x: event.clientX, y: event.clientY };
      const target = event.target as HTMLElement;
      if (activeImgRef.current && (target === activeImgRef.current.surfaceElement || activeImgRef.current.surfaceElement.contains(target) || target.closest(TRANSLATE_CONTROL_SELECTOR))) {
        cancelHide();
        cancelHoverRaf();
        return;
      }
      pendingHoverEvent = event;
      if (hoverRafId !== null) return;

      const schedule = typeof requestAnimationFrame === 'function'
        ? requestAnimationFrame
        : (cb: FrameRequestCallback) => window.setTimeout(cb, 16);

      hoverRafId = schedule(() => {
        hoverRafId = null;
        const currentEvent = pendingHoverEvent;
        pendingHoverEvent = null;
        if (!currentEvent) return;

        const mediaTarget = resolveHoverMediaTarget(currentEvent, getActiveCustomSelector());
        if (!mediaTarget) return;
        // WORKAROUND: [Tolerance halo cancels hide on exit] -> surfaceContainsPoint forgives
        // up to POINTER_TOLERANCE_PX (3px), so a cursor that just LEFT the image can still
        // resolve to it via a container's img descendant. Slow exits emit a mouseover inside
        // that halo which cancels the pending hide (button never hides); fast exits skip past
        // the halo between coalesced events (button hides) — the reported speed-dependence.
        // When the resolver returns the SAME surface but the cursor is strictly outside its
        // rect, treat it as a genuine leave and let the pending hide run.
        if (activeImgRef.current && mediaTarget.surfaceElement === activeImgRef.current.surfaceElement) {
          const rect = mediaTarget.surfaceElement.getBoundingClientRect();
          const strictlyOutside = currentEvent.clientX < rect.left || currentEvent.clientX > rect.right || currentEvent.clientY < rect.top || currentEvent.clientY > rect.bottom;
          if (strictlyOutside) return;
        }
        cancelHide();
        registerMediaTarget(mediaTarget);
        setActiveImg({ ...mediaTarget, overlayId: getOverlayId(mediaTarget.surfaceElement) });
      });
    };
    const handleMouseOut = (event: MouseEvent) => {
      cancelHoverRaf();
      // WORKAROUND: [Document-exit coordinates resurrect cleared pointer] -> a mouseout with
      // no relatedTarget means the pointer left the window entirely. Reading shortcuts rely
      // on lastCursorPositionRef being null at that moment to reject Alt+Shift+Z/F with no
      // live target; writing the stale exit coordinates back (this listener registers after
      // the shortcut listener) would let a command translate the last-hovered image after
      // the user already left the page. Hide scheduling below still runs as usual.
      if (event.relatedTarget) {
        lastCursorPositionRef.current = { x: event.clientX, y: event.clientY };
      }
      const current = activeImgRef.current;
      if (!current) return;
      const target = event.target as HTMLElement;
      const relatedTarget = event.relatedTarget as HTMLElement | null;
      if (relatedTarget && (relatedTarget === current.surfaceElement || current.surfaceElement.contains(relatedTarget) || relatedTarget.closest(TRANSLATE_CONTROL_SELECTOR))) {
        cancelHide();
        return;
      }
      if (target === current.surfaceElement || current.surfaceElement.contains(target) || target.closest(TRANSLATE_CONTROL_SELECTOR)) scheduleHide();
    };

    // WORKAROUND: [Scrolling fires no boundary events] -> mouseover/mouseout only fire when
    // the pointer crosses element edges, so scrolling a tall page under a stationary cursor
    // went unnoticed: the pending hover-hide killed the button mid-scroll and nothing
    // re-showed it until the cursor physically re-entered the image. While scrolling,
    // cancel the pending hide; once scrolling settles, re-resolve the media target at the
    // last cursor position — the button follows the image actually under the cursor, and
    // hides only when that point genuinely has no media (a gap or outside the reader).
    const SCROLL_RESOLVE_DEBOUNCE_MS = 120;
    let scrollResolveTimeoutId: number | null = null;

    const resolveHoverAtCursor = (): void => {
      const cursor = lastCursorPositionRef.current;
      if (!cursor) return;
      const mediaTarget = resolveMediaTargetAtPoint(cursor.x, cursor.y, getActiveCustomSelector());
      if (mediaTarget) {
        cancelHide();
        if (!activeImgRef.current || activeImgRef.current.surfaceElement !== mediaTarget.surfaceElement) {
          registerMediaTarget(mediaTarget);
          setActiveImg({ ...mediaTarget, overlayId: getOverlayId(mediaTarget.surfaceElement) });
        }
      } else if (activeImgRef.current) {
        scheduleHide();
      }
    };

    const handleScroll = (): void => {
      cancelHide();
      if (scrollResolveTimeoutId !== null) window.clearTimeout(scrollResolveTimeoutId);
      scrollResolveTimeoutId = window.setTimeout(() => {
        scrollResolveTimeoutId = null;
        resolveHoverAtCursor();
      }, SCROLL_RESOLVE_DEBOUNCE_MS);
    };

    document.addEventListener('mouseover', handleMouseOver, { passive: true });
    document.addEventListener('mouseout', handleMouseOut, { passive: true });
    // Keep the cursor position continuously fresh — the hide-time position check and the
    // scroll re-resolve both rely on it, and boundary events alone leave it stale while
    // the pointer glides within one element.
    const handleMouseMove = (event: MouseEvent): void => {
      lastCursorPositionRef.current = { x: event.clientX, y: event.clientY };
    };
    document.addEventListener('mousemove', handleMouseMove, { passive: true });
    window.addEventListener('scroll', handleScroll, { passive: true, capture: true });
    return () => {
      cancelHide();
      cancelHoverRaf();
      if (scrollResolveTimeoutId !== null) window.clearTimeout(scrollResolveTimeoutId);
      document.removeEventListener('mouseover', handleMouseOver);
      document.removeEventListener('mouseout', handleMouseOut);
      document.removeEventListener('mousemove', handleMouseMove);
      window.removeEventListener('scroll', handleScroll, { capture: true } as any);
    };
  }, [isEnabled, mode]);

  /**
   * One control per surface: all images in Persistent mode, the hovered image in Hover mode,
   * plus every pending job so a spinner stays pinned to the image it belongs to while the
   * pointer moves elsewhere. Active wins over a duplicate pending entry because it carries
   * the freshest target.
   */
  const overlayImages = useMemo(() => {
    const byId = new Map<string, OverlayImage>();
    if (mode === 'persistent') {
      for (const image of consistentImages) byId.set(image.overlayId, image);
    }
    for (const image of pendingImages.values()) byId.set(image.overlayId, image);
    if (activeImg) byId.set(activeImg.overlayId, activeImg);
    return [...byId.values()];
  }, [mode, consistentImages, pendingImages, activeImg]);

  if (!isEnabled) return null;

  return (
    <>
      {isSnipping && (
        <ScreenSnipper
          onComplete={handleCropComplete}
          onCancel={() => setIsSnipping(false)}
        />
      )}

      {crops.map((crop) => (
        <CropOverlayBox
          key={crop.id}
          crop={crop}
          onTranslate={handleTranslateCrop}
          onReset={handleResetCrop}
          onGeometryChange={handleGeometryChange}
          onToggleOriginal={handleToggleOriginal}
          onRemove={handleRemoveCrop}
        />
      ))}

      {overlayImages.map((image) => (
        <TranslateButton
          key={image.overlayId}
          target={image}
          srcUrl={image.srcUrl}
          anchorElement={image.surfaceElement}
          isTranslating={translatingUrls.has(image.srcUrl)}
          onTranslate={(srcUrl) => requestTranslation(srcUrl, image)}
        />
      ))}

      {/* Full-Screen Distraction-Free Chapter Reader Modal */}
      <ChapterReaderModal
        isOpen={isReaderOpen}
        onClose={() => {
          setIsReaderOpen(false);
          isCustomReaderRef.current = false;
          refreshChapterPages();
        }}
        pages={chapterPages}
        title={document.title}
        onExportZip={async () => {
          const translatedPages = chapterPages.filter((p) => p.isTranslated && p.translatedUrl);
          if (translatedPages.length === 0) return;
          const recordsToExport: ChapterImageRecord[] = translatedPages.map((page, idx) => ({
            originalUrl: page.url,
            translatedUrl: page.translatedUrl!,
            sourcePage: window.location.href,
            documentPath: null,
            documentY: page.top,
            sequence: idx + 1,
          }));
          await chapterExporter.exportChapter(recordsToExport);
        }}
        onTranslateAll={handleTranslateChapter}
        onMissingOriginal={originalCopy}
        startPage={(!isCustomReaderRef.current && galleryAddress(window.location.href)?.page) || 1}
        isTranslatingChapter={isTranslatingChapter}
      />

      {/* Floating Reader Launch Pill */}
      {!isReaderOpen && !isPillDismissed && (
        <ChapterReaderFloatingPill
          pageCount={chapterPages.length}
          onOpen={() => {
            isCustomReaderRef.current = false;
            refreshChapterPages();
            setIsReaderOpen(true);
          }}
          onDismiss={() => setIsPillDismissed(true)}
        />
      )}
    </>
  );
}

try {
  let overlayRoot = document.getElementById('lat-global-overlay');
  if (!overlayRoot) {
    overlayRoot = document.createElement('div');
    overlayRoot.id = 'lat-global-overlay';
    overlayRoot.style.display = 'contents';
    document.body.appendChild(overlayRoot);
  }

  let root = (overlayRoot as any)._reactRoot;
  if (!root) {
    root = createRoot(overlayRoot);
    (overlayRoot as any)._reactRoot = root;
  }
  root.render(<GlobalOverlay />);
  console.log('[Content Script] Initialized Lat image translation overlay.');
} catch (error) {
  console.error('[Content Script] Failed to initialize overlay:', error);
}

// Revoke any created same-origin Blob URLs when the tab/window is unloaded
window.addEventListener('beforeunload', () => {
  for (const objUrl of activeObjectUrls) {
    try {
      URL.revokeObjectURL(objUrl);
    } catch {}
  }
  activeObjectUrls.clear();
});
