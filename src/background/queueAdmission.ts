/**
 * Admission policy for translation queue requests.
 *
 * Extracted from the background entrypoint so the decision (duplicate / capacity / accept)
 * and the per-URL batch summary can be unit-tested without a live service worker. The policy
 * is unchanged: an in-flight job that is still making progress owns its URL, the batch panel
 * gets a larger cap than interactive requests, and a full queue rejects the request instead
 * of silently acknowledging it.
 */

import { GALLERY_AHEAD_PAGES, isGalleryPicture } from '../shared/gallery';
import { AHEAD_PAGES } from '../shared/variant';

/** Upper bound for interactive (hover/crop/context-menu) queue slots. */
export const MAX_INTERACTIVE_QUEUE_CAPACITY = 10;

/** Upper bound for the batch chapter scanner, which submits whole chapters at once. */
export const MAX_BATCH_QUEUE_CAPACITY = 100;

/** User-facing reason attached to a rejected request. */
export const QUEUE_FULL_REASON =
  'Translation queue is full. Please wait for current images to finish.';

/** Default interactive slots when popup state carries no concurrency value. */
const DEFAULT_INTERACTIVE_CAPACITY = 3;

/**
 * Koharu surgery (speed): Auto-Translate queues the next pages ahead of the reader, so the
 * interactive queue keeps at least this many slots whatever the popup's concurrency says
 * (pages still run one at a time).
 */
export const MIN_INTERACTIVE_QUEUE_CAPACITY = 6;

/** Admission outcomes shared by the queue, the message handlers, and the batch panel. */
export type QueueAdmission =
  | { status: 'queued' }
  | { status: 'duplicate' }
  | { status: 'rejected'; reason: string };

/** Response body returned to `TRANSLATE_IMAGE` and `TRANSLATE_CAPTURED_IMAGE` senders. */
export type TranslationAck =
  | { status: 'queued' }
  | { status: 'error'; error: string };

/**
 * Converts an admission result into the ack both image message handlers return.
 *
 * The original bug was a blind `{status:'queued'}` for every request, including a rejected
 * one, which left the caller showing a spinner forever. Keep the mapping in one tested place.
 *
 * @param admission - Result returned by `queueTranslation` or `queueCapturedTranslation`.
 * @returns `queued` for an admitted or already-running URL, `error` for a capacity rejection.
 */
export function toTranslationAck(admission: QueueAdmission): TranslationAck {
  return admission.status === 'rejected'
    ? { status: 'error', error: admission.reason }
    : { status: 'queued' };
}

/** Inputs for one admission decision. */
export interface QueueAdmissionInput {
  /** Whether an in-flight job already owns this URL. */
  inFlight: boolean;
  /**
   * Whether that job may be treated as abandoned.
   *
   * The background owns the staleness rule (it depends on the job status and the no-progress
   * window), so this module never re-derives it from a fixed timeout.
   */
  inFlightIsStale: boolean;
  /** Rows currently waiting in the queue. */
  queuedCount: number;
  /** Resolved capacity for the requesting surface. */
  capacity: number;
}

/**
 * Decides whether a translation request may enter the queue.
 *
 * @param input - In-flight state, queued count, and resolved capacity.
 * @returns `duplicate` (an active job already owns the URL), `rejected` (queue full), or `queued`.
 */
export function classifyQueueAdmission({
  inFlight,
  inFlightIsStale,
  queuedCount,
  capacity,
}: QueueAdmissionInput): QueueAdmission {
  if (inFlight && !inFlightIsStale) {
    return { status: 'duplicate' };
  }
  if (queuedCount >= capacity) {
    return { status: 'rejected', reason: QUEUE_FULL_REASON };
  }
  return { status: 'queued' };
}

/**
 * Chooses the next queued job: the one most recently seen on screen, otherwise the oldest.
 *
 * @param queued - Jobs in 'queued' status.
 * @returns The job to run next, or undefined when none is queued.
 */
export function pickNextQueuedJob<T extends { id?: number; priority?: number }>(queued: T[]): T | undefined {
  let best: T | undefined;
  for (const job of queued) {
    if (!best) { best = job; continue; }
    const p = job.priority ?? 0;
    const bp = best.priority ?? 0;
    if (p > bp || (p === bp && (job.id ?? Infinity) < (best.id ?? Infinity))) best = job;
  }
  return best;
}

/** What is known of a waiting job here. */
interface WaitingJob { id?: number; priority?: number; tabId?: number; srcUrl?: string }

/**
 * Pages the reader has turned past must not keep the next ones out of the queue: a request competes only with waiting jobs
 * that are at least as urgent. Requests without a priority (a click, a whole chapter) compete with all of them.
 *
 * @param waiting - Jobs in 'queued' status.
 * @param priority - Priority of the request, if any.
 * @returns How many of them count against the request.
 */
export function countCompeting(waiting: WaitingJob[], priority?: number): number {
  return waiting.filter((job) => (job.priority ?? 0) >= (priority ?? 0)).length;
}

/**
 * Chooses the jobs that leave the queue for a more urgent page, so that it does not grow with every page skimmed over.
 * Only pages that automatic mode asked for (they have a priority) of the same tab may leave; it asks again when they are read.
 *
 * @param waiting - Jobs in 'queued' status.
 * @param request - Priority and tab of the page that was let in.
 * @param capacity - Capacity that applied to it.
 * @returns The least urgent jobs beyond that capacity.
 */
export function pickPutOffJobs<T extends WaitingJob>(waiting: T[], { priority, tabId }: Pick<WaitingJob, 'priority' | 'tabId'>, capacity: number): T[] {
  if (!priority) return [];
  return waiting
    .filter((job) => job.priority && job.priority < priority && job.tabId === tabId && !isGalleryPicture(job.srcUrl ?? ''))
    .sort((a, b) => a.priority! - b.priority!)
    .slice(0, Math.max(0, waiting.length + 1 - capacity));
}

/** Places kept for pages on screen when the queue is full of pages asked for in advance. */
const ON_SCREEN_ROOM = 4;

/**
 * Resolves the queue capacity for the requesting surface.
 *
 * @param concurrency - User-configured interactive concurrency, if any.
 * @param isBatch - Whether the request comes from the batch chapter scanner.
 * @param isGallery - Whether it is a page of a gallery, whose next pages are translated in advance (shared/gallery.ts).
 * @param onScreen - Whether the reader is looking at it: pages asked for in advance must not keep it out.
 * @returns Batch cap for batch requests, otherwise the clamped interactive cap.
 */
export function resolveQueueCapacity(concurrency: number | undefined, isBatch: boolean, isGallery = false, onScreen = false): number {
  if (isBatch) return MAX_BATCH_QUEUE_CAPACITY;
  if (onScreen) return resolveQueueCapacity(concurrency, false, isGallery) + ON_SCREEN_ROOM;
  // Room for the pages ahead of the reader twice over: after a jump the old ones are still waiting.
  const ahead = Math.max(AHEAD_PAGES, isGallery ? GALLERY_AHEAD_PAGES : 0);
  if (ahead > 0) return MAX_INTERACTIVE_QUEUE_CAPACITY + 2 * ahead;
  return Math.min(
    MAX_INTERACTIVE_QUEUE_CAPACITY,
    Math.max(MIN_INTERACTIVE_QUEUE_CAPACITY, concurrency || DEFAULT_INTERACTIVE_CAPACITY)
  );
}

/** Per-URL outcome of a batch enqueue attempt. */
export interface BatchQueueOutcome {
  queuedUrls: string[];
  rejected: Array<{ url: string; error: string }>;
}

/**
 * Enqueues every URL, recording which requests were accepted and why others were not.
 *
 * A `duplicate` counts as accepted: an active job already owns that URL and will notify
 * the page when it finishes. A thrown enqueue failure becomes a rejection entry instead of
 * aborting the whole batch.
 *
 * @param urls - Image URLs submitted by the batch panel.
 * @param queueOne - Queue admission function for a single URL.
 * @returns Accepted URLs and per-URL rejection reasons.
 */
export async function runBatchQueue(
  urls: string[],
  queueOne: (url: string) => Promise<QueueAdmission>
): Promise<BatchQueueOutcome> {
  const queuedUrls: string[] = [];
  const rejected: Array<{ url: string; error: string }> = [];

  for (const url of urls) {
    try {
      const admission = await queueOne(url);
      if (admission.status === 'rejected') {
        rejected.push({ url, error: admission.reason });
      } else {
        queuedUrls.push(url);
      }
    } catch (error) {
      rejected.push({
        url,
        error: error instanceof Error ? error.message : String(error),
      });
    }
  }

  return { queuedUrls, rejected };
}
