/**
 * Hands a page from the background to the offscreen document without going through the database.
 *
 * chrome.runtime messages carry JSON only, so the picture used to be stored first and read back (about 30 ms). A
 * BroadcastChannel between the two extension contexts carries the Blob itself; storing goes on beside it. The database
 * stays the way out when nothing arrives (a restarted background, a job queued earlier).
 */
const CHANNEL = 'lat-page';
const KEEP = 4;

/** A job's own page goes by the job's number, a picture beside it in a strip by `number:above` or `number:below`. */
type PageKey = number | string;
interface Handoff { jobId: PageKey; blob: Blob }

let sender: BroadcastChannel | null = null;

/** Background: sends a page along. Returns false when there is no channel to send it through. */
export function handPageOver(jobId: PageKey, blob: Blob): boolean {
  if (typeof BroadcastChannel === 'undefined') return false;
  try {
    sender ??= new BroadcastChannel(CHANNEL);
    sender.postMessage({ jobId, blob } satisfies Handoff);
    return true;
  } catch (error) {
    console.warn('[PageHandoff] The page goes through the database:', error);
    return false;
  }
}

const pages = new Map<PageKey, Blob>();
const waiting = new Map<PageKey, (blob: Blob) => void>();
let receiver: BroadcastChannel | null = null;

/** Offscreen document: listens for pages. Called once, before the first job can arrive. */
export function receivePages(): void {
  if (receiver || typeof BroadcastChannel === 'undefined') return;
  receiver = new BroadcastChannel(CHANNEL);
  receiver.onmessage = ({ data }: MessageEvent<Handoff>) => {
    const wanted = waiting.get(data.jobId);
    if (wanted) return wanted(data.blob);
    pages.set(data.jobId, data.blob);
    while (pages.size > KEEP) pages.delete(pages.keys().next().value!);
  };
}

/** Offscreen document: the page of a job, waiting up to `ms` for one announced as handed over; null: look in the database. */
export function takePage(jobId: PageKey, ms: number): Promise<Blob | null> {
  const blob = pages.get(jobId);
  pages.delete(jobId);
  if (blob || !receiver || ms <= 0) return Promise.resolve(blob ?? null);
  return new Promise((resolve) => {
    const done = (page: Blob | null) => {
      clearTimeout(timer);
      waiting.delete(jobId);
      resolve(page);
    };
    const timer = setTimeout(() => done(null), ms);
    waiting.set(jobId, done);
  });
}
