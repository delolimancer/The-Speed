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
  if (raw && EXTENSION_UNREACHABLE_PATTERN.test(raw)) {
    return 'Lost contact with the extension. Reload the page, then translate again.';
  }
  return `Translation failed. ${CROP_RETRY_HINT}`;
}
