/**
 * Shared classifiers for translation failure messages.
 *
 * Both the auto-translate retry policy and the crop overlay's user-facing copy need to
 * recognize the same background rejection reason, so the pattern lives in one place
 * instead of being re-derived at each call site.
 */

/** Matches the background queue-capacity rejection reason. */
const QUEUE_FULL_PATTERN = /queue is full|maximum capacity/i;

/**
 * Tests whether a failure message represents a transient queue-capacity rejection.
 *
 * @param message - Error text returned by background or the runtime.
 * @returns Whether the failure is the queue-capacity rejection.
 */
export function isQueueFullError(message?: string | null): boolean {
  return Boolean(message && QUEUE_FULL_PATTERN.test(message));
}

/**
 * The failure of a page whose in-browser engine went down or hangs. That is what Chrome does with it when the PC has no
 * memory left for the models (3.4 GB; measured with 2.0 GB: closed after 4 s or stuck for good). The native engine reads
 * the pages without any of this.
 */
export const ENGINE_DOWN_ERROR = 'The in-browser engine was closed while it had the page: the PC is probably out of memory.';

/** What the button on a picture says then. */
export const ENGINE_DOWN_LABEL = 'Low on memory? Close some tabs, then click';

/** @returns Whether the browser's answer to a page means that the engine's document is gone. */
export function isEngineGone(message?: string | null): boolean {
  return Boolean(message && /message channel closed before a response/i.test(message));
}

/** Retry instruction shared by every crop failure state. */
export const CROP_RETRY_HINT = 'Press "Translate this area" to try again.';

/** Failures that mean the content script lost its background connection. */
const EXTENSION_UNREACHABLE_PATTERN =
  /could not establish connection|receiving end does not exist|extension context invalidated|failed to fetch|networkerror|load failed/i;

/**
 * Converts a raw crop-translation failure into user-facing recovery copy.
 *
 * The raw message stays in console logs; the overlay shows what the user can do next
 * instead of transport errors or pipeline internals.
 *
 * @param raw - Error text from background, the runtime, or a thrown exception.
 * @returns Friendly failure copy with a recovery step.
 */
export function formatCropTranslationError(raw?: string | null): string {
  if (isQueueFullError(raw)) {
    return 'The queue is full. Wait for a few pages to finish, then try again.';
  }
  if (raw === ENGINE_DOWN_ERROR) {
    return `The PC is probably out of memory. Close some tabs or apps. ${CROP_RETRY_HINT}`;
  }
  if (raw && EXTENSION_UNREACHABLE_PATTERN.test(raw)) {
    return 'Lost contact with the extension. Reload the page, then translate again.';
  }
  return `Translation failed. ${CROP_RETRY_HINT}`;
}
