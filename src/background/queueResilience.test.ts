import 'fake-indexeddb/auto';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

// The base limits: a copy that translates pages ahead has a longer queue.
vi.mock('../shared/variant', async (original) => ({ ...await original<typeof import('../shared/variant')>(), AHEAD_PAGES: 0 }));

// Controllable chrome stubs shared between the hoisted block and the tests. The
// background module is imported once, so per-test variation happens through this state.
const offscreenState = vi.hoisted(() => {
  const state = {
    // Behavior of the offscreen document for job messages.
    sendMessageBehavior: 'hang' as 'hang' | 'pong' | 'no-receiver' | 'respond-after-first' | 'gpu-crash' | 'channel-closed',
    // Custom error response when simulating pipeline/GPU crash
    customError: '',
    // Whether the document answers the OFFSCREEN_PING health probe.
    pingBehavior: 'pong' as 'pong' | 'hang',
    // Number of job (non-ping) messages the stub has received.
    jobMessageCount: 0,
    // 'channel-closed': how many jobs in a row lose the document.
    closedJobs: 1,
    // When > 0, a job message is answered after this many milliseconds instead of never.
    answerAfterMs: 0,
    // Mirrors chrome.offscreen's view of the document lifecycle.
    hasDocument: false,
    createdCount: 0,
    closedCount: 0,
    reset(): void {
      state.sendMessageBehavior = 'hang';
      state.customError = '';
      state.pingBehavior = 'pong';
      state.jobMessageCount = 0;
      state.closedJobs = 1;
      state.answerAfterMs = 0;
      state.hasDocument = false;
      state.createdCount = 0;
      state.closedCount = 0;
    },
  };
  const stubListener = { addListener: vi.fn() };

  (globalThis as any).chrome = {
    ...((globalThis as any).chrome || {}),
    contextMenus: {
      removeAll: vi.fn((cb?: () => void) => cb?.()),
      create: vi.fn(),
      onClicked: stubListener,
    },
    storage: {
      local: {
        get: vi.fn(async () => ({})),
        set: vi.fn(async () => undefined),
      },
    },
    tabs: {
      sendMessage: vi.fn(() => Promise.resolve()),
    },
    offscreen: {
      Reason: { WORKERS: 'WORKERS' },
      hasDocument: vi.fn(async () => state.hasDocument),
      createDocument: vi.fn(async () => {
        state.createdCount += 1;
        state.hasDocument = true;
      }),
      closeDocument: vi.fn(async () => {
        state.closedCount += 1;
        state.hasDocument = false;
      }),
    },
    runtime: {
      ...((globalThis as any).chrome?.runtime ?? {}),
      onMessage: stubListener,
      onStartup: stubListener,
      onInstalled: stubListener,
      sendMessage: vi.fn((message: any, callback?: (response: any) => void) => {
        const isPing = message?.type === 'OFFSCREEN_PING';
        // JOB_STATUS_CHANGED is a runtime broadcast to extension pages, not a dispatch to the
        // offscreen pipeline; counting it would corrupt the crash-recovery retry bookkeeping.
        const isStatusBroadcast = message?.type === 'JOB_STATUS_CHANGED';
        if (!isPing && !isStatusBroadcast) state.jobMessageCount += 1;
        const behavior = isPing ? state.pingBehavior : state.sendMessageBehavior;
        const respond = (response: any): void => {
          if (!callback) return;
          callback(response);
          delete (globalThis as any).chrome.runtime.lastError;
        };
        if (behavior === 'hang' && state.answerAfterMs > 0) {
          setTimeout(() => respond({ status: 'success', bakedBase64: 'data:image/png;base64,slow' }), state.answerAfterMs);
          return;
        }
        if (behavior === 'pong') {
          respond({ status: 'success', bakedBase64: 'data:image/png;base64,mock' });
          return;
        }
        if (behavior === 'gpu-crash') {
          // If first job, trigger crash; on subsequent jobs after recovery, succeed
          if (state.jobMessageCount === 1) {
            respond({
              status: 'error',
              error: state.customError || 'Error: kernel "[Transpose] Transpose" is not allowed to be called recursively',
            });
            return;
          }
          respond({ status: 'success', bakedBase64: 'data:image/png;base64,mock' });
          return;
        }
        if (behavior === 'channel-closed') {
          // First job(s): the document's response callback disappears without an answer.
          if (state.jobMessageCount <= state.closedJobs) {
            if (callback) {
              (globalThis as any).chrome.runtime.lastError = {
                message:
                  'A listener indicated an asynchronous response by returning true, but the message channel closed before a response was received',
              };
              callback(undefined);
              delete (globalThis as any).chrome.runtime.lastError;
            }
            return;
          }
          respond({ status: 'success', bakedBase64: 'data:image/png;base64,mock' });
          return;
        }
        if (behavior === 'respond-after-first' && state.jobMessageCount > 1) {
          // Later attempts reach the fully booted document.
          respond({ status: 'success' });
          return;
        }
        if (behavior === 'no-receiver' || behavior === 'respond-after-first') {
          // First attempt: the document has not registered its listener yet.
          if (callback) {
            (globalThis as any).chrome.runtime.lastError = {
              message: 'Could not establish connection. Receiving end does not exist.',
            };
            callback(undefined);
          }
          return;
        }
        // 'hang' (and 'respond-after-first' on the first attempt): never answer.
      }),
    },
  };
  return state;
});

import {
  noteJobActivity,
  jobActivityAtFor,
  noteOffscreenActivity,
  reclaimStaleJobs,
  resetOrphanedInFlightJobs,
  sendMessageToOffscreen,
  JOB_STALL_TIMEOUT_MS,
  MAX_JOB_WAIT_MS,
  processQueue,
  queueTranslation,
} from './index';
import { db } from '../db';
import { ENGINE_DOWN_ERROR } from '../shared/translationErrors';

const STALE_WINDOW_MS = 2 * 60 * 1000;

/**
 * Waits until the recovery of a crashed job is over. It goes on for half a second after the job is marked as failed and
 * then wakes the queue once more: left running, it takes the next test's job while that test is still setting up.
 *
 * @param jobId - The job that crashed.
 * @param errors - Spy on console.error, which the queue tells when the crashed job has been dealt with.
 */
async function waitForRecovery(jobId: number, errors: { mock: { calls: unknown[][] } }): Promise<void> {
  await vi.waitFor(() => expect(errors.mock.calls.some(([text]) => String(text).includes(`Unhandled error processing job ${jobId}`))).toBe(true), { timeout: 5000 });
  await new Promise((r) => setTimeout(r, 50));
}

/**
 * Removes every Lat record so each test starts from an empty queue.
 *
 * @returns Resolves once all tables are cleared.
 */
async function clearDatabase(): Promise<void> {
  await db.transaction('rw', db.tables, async () => {
    await Promise.all(db.tables.map((table) => table.clear()));
  });
}

beforeEach(async () => {
  offscreenState.reset();
  vi.clearAllMocks();
  await clearDatabase();
});

afterEach(async () => {
  vi.useRealTimers();
  await clearDatabase();
});

describe('sendMessageToOffscreen timeout', () => {
  it('rejects with a timeout error when the offscreen never responds, leaving a live document alone', async () => {
    vi.useFakeTimers();
    offscreenState.sendMessageBehavior = 'hang';
    offscreenState.pingBehavior = 'pong'; // Health probe answered: document is alive.

    const pending = sendMessageToOffscreen({ type: 'PROCESS_JOB', payload: { jobId: 1 } }, 200);
    const expectation = expect(pending).rejects.toThrow('Message PROCESS_JOB to offscreen timed out after 200ms');
    await vi.advanceTimersByTimeAsync(500);
    await expectation;

    // A responsive document must not be torn down mid-work.
    expect(offscreenState.closedCount).toBe(0);
    expect(offscreenState.createdCount).toBe(1);
  });

  it('tears down and recreates a zombie offscreen that also fails its health probe', async () => {
    vi.useFakeTimers();
    offscreenState.sendMessageBehavior = 'hang';
    offscreenState.pingBehavior = 'hang'; // Zombie: never answers anything.

    const pending = sendMessageToOffscreen({ type: 'PROCESS_JOB', payload: { jobId: 1 } }, 200);
    const expectation = expect(pending).rejects.toThrow('Message PROCESS_JOB to offscreen timed out after 200ms');
    // Covers the 200ms job race, the 3s health probe, and the 500ms recreate pause.
    await vi.advanceTimersByTimeAsync(5000);
    await expectation;

    expect(offscreenState.closedCount).toBe(1);
    expect(offscreenState.createdCount).toBe(2); // Initial boot + recreation.
    expect(offscreenState.hasDocument).toBe(true);
  });

  it('keeps a first-run job alive while its model download reports progress', async () => {
    vi.useFakeTimers();
    offscreenState.sendMessageBehavior = 'hang';
    offscreenState.answerAfterMs = 5 * 60 * 1000; // Far past the 60s job budget.

    const started = Date.now();
    const pending = sendMessageToOffscreen({ type: 'PROCESS_JOB', payload: { jobId: 1 } }, 60 * 1000, {
      stallTimeoutMs: JOB_STALL_TIMEOUT_MS,
      maxTotalMs: MAX_JOB_WAIT_MS,
      // Weight downloads report progress continuously, so activity is always fresh.
      readActivityAt: () => Date.now(),
    });
    const expectation = expect(pending).resolves.toMatchObject({ status: 'success' });

    await vi.advanceTimersByTimeAsync(5 * 60 * 1000 + 1000);
    await expectation;
    expect(Date.now() - started).toBeGreaterThan(60 * 1000);
  });

  it('does not inherit the silence before it as its own stall', async () => {
    // The activity timestamp is global. A user who reads a page for a few minutes and then hits
    // translate started a job whose first wait slice already measured minutes of "no progress", so
    // it aborted in ~5s (the browser log showed 67s and 231s for jobs seconds old). Silence that
    // happened before the wait began cannot be evidence about this job.
    vi.useFakeTimers();
    offscreenState.sendMessageBehavior = 'hang';
    offscreenState.answerAfterMs = 6000;

    const pending = sendMessageToOffscreen({ type: 'PROCESS_JOB', payload: { jobId: 1 } }, 60 * 1000, {
      stallTimeoutMs: JOB_STALL_TIMEOUT_MS,
      maxTotalMs: MAX_JOB_WAIT_MS,
      // Nothing has spoken to the background for five minutes.
      readActivityAt: () => Date.now() - 5 * 60 * 1000,
    });
    const expectation = expect(pending).resolves.toMatchObject({ status: 'success' });

    await vi.advanceTimersByTimeAsync(10_000);
    await expectation;
  });

  it('abandons a job that stops reporting progress', async () => {
    vi.useFakeTimers();
    offscreenState.sendMessageBehavior = 'hang';

    const pending = sendMessageToOffscreen({ type: 'PROCESS_JOB', payload: { jobId: 1 } }, 60 * 1000, {
      stallTimeoutMs: 30_000,
      maxTotalMs: MAX_JOB_WAIT_MS,
      // Nothing has reported progress since the job started.
      readActivityAt: () => Date.now() - 60_000,
    });
    const expectation = expect(pending).rejects.toThrow(/made no progress/);
    await vi.advanceTimersByTimeAsync(60_000);
    await expectation;
  });

  it('caps the wait even while progress keeps arriving', async () => {
    vi.useFakeTimers();
    offscreenState.sendMessageBehavior = 'hang';

    const pending = sendMessageToOffscreen({ type: 'PROCESS_JOB', payload: { jobId: 1 } }, 60 * 1000, {
      stallTimeoutMs: 30_000,
      maxTotalMs: 60_000,
      readActivityAt: () => Date.now(),
    });
    const expectation = expect(pending).rejects.toThrow(/wait ceiling/);
    await vi.advanceTimersByTimeAsync(120_000);
    await expectation;
  });

  it('retries while the offscreen is still booting, then succeeds', async () => {
    vi.useFakeTimers();
    offscreenState.sendMessageBehavior = 'respond-after-first';

    const pending = sendMessageToOffscreen({ type: 'PROCESS_JOB', payload: { jobId: 1 } }, 1000);
    await vi.advanceTimersByTimeAsync(300);
    await expect(pending).resolves.toEqual({ status: 'success' });
  });
});

describe('stale job reclamation', () => {
  it('fails only stale in-flight jobs, notifies their tabs, and leaves live jobs untouched', async () => {
    const now = Date.now();
    const staleProcessingId = await db.translationJobs.add({
      timestamp: now - STALE_WINDOW_MS - 1000,
      status: 'processing',
      srcUrl: 'https://cdn.example.com/page_001.webp',
      tabId: 1,
    });
    const freshDownloadingId = await db.translationJobs.add({
      timestamp: now - 10_000,
      status: 'downloading',
      srcUrl: 'https://cdn.example.com/page_002.webp',
      tabId: 1,
    });
    const staleCompletedId = await db.translationJobs.add({
      timestamp: now - STALE_WINDOW_MS - 1000,
      status: 'completed',
      srcUrl: 'https://cdn.example.com/page_003.webp',
      tabId: 1,
    });
    const staleCaptureId = await db.translationJobs.add({
      timestamp: now - STALE_WINDOW_MS - 1000,
      status: 'processing',
      srcUrl: 'lat-capture:abc123',
      tabId: 2,
    });

    await reclaimStaleJobs();

    expect((await db.translationJobs.get(staleProcessingId))?.status).toBe('error');
    expect((await db.translationJobs.get(staleCaptureId))?.status).toBe('error');
    expect((await db.translationJobs.get(freshDownloadingId))?.status).toBe('downloading');
    expect((await db.translationJobs.get(staleCompletedId))?.status).toBe('completed');

    const sendMessage = vi.mocked((globalThis as any).chrome.tabs.sendMessage);
    expect(sendMessage).toHaveBeenCalledTimes(2);
    expect(sendMessage).toHaveBeenCalledWith(1, {
      type: 'TRANSLATION_ERROR',
      payload: { originalUrl: 'https://cdn.example.com/page_001.webp', error: expect.any(String) },
    });
    expect(sendMessage).toHaveBeenCalledWith(2, {
      type: 'CAPTURE_TRANSLATION_ERROR',
      payload: { requestId: 'abc123', error: expect.any(String) },
    });
  });

  it('keeps a job whose heartbeat is current even when its row timestamp is stale', async () => {
    const now = Date.now();
    const processingId = await db.translationJobs.add({
      timestamp: now - STALE_WINDOW_MS - 1000,
      status: 'processing',
      srcUrl: 'https://cdn.example.com/page_long.webp',
      tabId: 1,
    });
    const downloadingId = await db.translationJobs.add({
      timestamp: now - STALE_WINDOW_MS - 1000,
      status: 'downloading',
      srcUrl: 'https://cdn.example.com/page_slow_fetch.webp',
      tabId: 1,
    });
    // The offscreen JOB_PROGRESS heartbeat and the pre-fetch heartbeat only reach the
    // in-memory activity map, not the row.
    noteJobActivity(processingId!, now);
    noteJobActivity(downloadingId!, now);

    await reclaimStaleJobs();

    expect((await db.translationJobs.get(processingId))?.status).toBe('processing');
    expect((await db.translationJobs.get(downloadingId))?.status).toBe('downloading');
    expect(vi.mocked((globalThis as any).chrome.tabs.sendMessage)).not.toHaveBeenCalled();
  });
});

describe('orphaned in-flight job reset', () => {
  it('fails every in-flight job from a previous session and notifies its tab', async () => {
    const downloadingId = await db.translationJobs.add({
      timestamp: Date.now(),
      status: 'downloading',
      srcUrl: 'https://cdn.example.com/page_004.webp',
      tabId: 3,
    });
    const processingId = await db.translationJobs.add({
      timestamp: Date.now(),
      status: 'processing',
      srcUrl: 'https://cdn.example.com/page_005.webp',
      tabId: 4,
    });
    const queuedId = await db.translationJobs.add({
      timestamp: Date.now(),
      status: 'queued',
      srcUrl: 'https://cdn.example.com/page_006.webp',
      tabId: 4,
    });

    await resetOrphanedInFlightJobs();

    expect((await db.translationJobs.get(downloadingId))?.status).toBe('error');
    expect((await db.translationJobs.get(processingId))?.status).toBe('error');
    expect((await db.translationJobs.get(queuedId))?.status).toBe('queued');

    const sendMessage = vi.mocked((globalThis as any).chrome.tabs.sendMessage);
    expect(sendMessage).toHaveBeenCalledTimes(2);
    expect(sendMessage).toHaveBeenCalledWith(3, {
      type: 'TRANSLATION_ERROR',
      payload: { originalUrl: 'https://cdn.example.com/page_004.webp', error: expect.any(String) },
    });
    expect(sendMessage).toHaveBeenCalledWith(4, {
      type: 'TRANSLATION_ERROR',
      payload: { originalUrl: 'https://cdn.example.com/page_005.webp', error: expect.any(String) },
    });
  });
});

async function waitForJobTerminalStatus(jobId: number, timeoutMs = 2000): Promise<string> {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    const job = await db.translationJobs.get(jobId);
    if (job?.status === 'completed' || job?.status === 'error') {
      return job.status;
    }
    await new Promise((r) => setTimeout(r, 20));
  }
  const job = await db.translationJobs.get(jobId);
  return job?.status || 'unknown';
}

describe('sequential queue processing', () => {
  it('processes jobs strictly sequentially, running at most one active job in offscreen', async () => {
    offscreenState.sendMessageBehavior = 'pong';

    // Pre-seed image blob so fetch is bypassed
    const mockBlob = new Blob(['mock'], { type: 'image/png' });

    const job1Id = (await db.translationJobs.add({
      timestamp: Date.now(),
      status: 'queued',
      srcUrl: 'https://cdn.example.com/page_010.webp',
      tabId: 1,
    })) as number;
    await db.images.add({ jobId: job1Id, rawImageBlob: mockBlob });

    const job2Id = (await db.translationJobs.add({
      timestamp: Date.now(),
      status: 'queued',
      srcUrl: 'https://cdn.example.com/page_011.webp',
      tabId: 1,
    })) as number;
    await db.images.add({ jobId: job2Id, rawImageBlob: mockBlob });

    // Calling processQueue should pull job 1 and process it
    await processQueue();
    const status1 = await waitForJobTerminalStatus(job1Id);
    expect(status1).toBe('completed');

    // After job 1 completes, processQueue will have pulled job 2
    const status2 = await waitForJobTerminalStatus(job2Id);
    expect(status2).toBe('completed');
  });
});

describe('final job status', () => {
  it.each([['pong', 'completed'], ['gpu-crash', 'error']] as const)('is not overwritten by a slow processing mark (%s)', async (behavior, expected) => {
    const jobId = (await db.translationJobs.add({
      timestamp: Date.now(), status: 'queued', srcUrl: 'https://cdn.example.com/slow_mark.webp', tabId: 10,
    })) as number;
    await db.images.add({ jobId, rawImageBlob: new Blob(['mock'], { type: 'image/png' }) });
    offscreenState.sendMessageBehavior = behavior;

    const update = db.translationJobs.update.bind(db.translationJobs) as (key: any, changes: any) => any;
    const spy = vi.spyOn(db.translationJobs, 'update').mockImplementation(((key: any, changes: any) => (
      changes.status === 'processing'
        ? new Promise((resolve) => setTimeout(resolve, 150)).then(() => update(key, changes))
        : update(key, changes)
    )) as any);
    try {
      await processQueue();
      await waitForJobTerminalStatus(jobId);
      await new Promise((resolve) => setTimeout(resolve, 250));
      expect((await db.translationJobs.get(jobId))?.status).toBe(expected);
    } finally {
      spy.mockRestore();
    }
  });
});

describe('WebGPU crash recovery', () => {
  it('recreates offscreen document on WebGPU kernel error, notifies tab, and processes next job cleanly', async () => {
    const errors = vi.spyOn(console, 'error').mockImplementation(() => {});
    const mockBlob = new Blob(['mock'], { type: 'image/png' });

    // Job 1 will fail with WebGPU recursive kernel error
    const job1Id = (await db.translationJobs.add({
      timestamp: Date.now(),
      status: 'queued',
      srcUrl: 'https://cdn.example.com/page_fail.webp',
      tabId: 10,
    })) as number;
    await db.images.add({ jobId: job1Id, rawImageBlob: mockBlob });

    // Job 2 is queued waiting
    const job2Id = (await db.translationJobs.add({
      timestamp: Date.now(),
      status: 'queued',
      srcUrl: 'https://cdn.example.com/page_succeed.webp',
      tabId: 10,
    })) as number;
    await db.images.add({ jobId: job2Id, rawImageBlob: mockBlob });

    // Set offscreen to crash on job 1, but succeed on job 2
    offscreenState.sendMessageBehavior = 'gpu-crash';
    offscreenState.customError = 'Error: kernel "[Transpose] Transpose" is not allowed to be called recursively';

    // Start processing
    await processQueue();

    // Wait for job 1 to hit the error handler
    const status1 = await waitForJobTerminalStatus(job1Id);
    expect(status1).toBe('error');

    // Tab 10 must have received TRANSLATION_ERROR
    const sendMessage = vi.mocked((globalThis as any).chrome.tabs.sendMessage);
    expect(sendMessage).toHaveBeenCalledWith(10, {
      type: 'TRANSLATION_ERROR',
      payload: {
        originalUrl: 'https://cdn.example.com/page_fail.webp',
        error: expect.stringContaining('recursively'),
      },
    });

    // Wait for offscreen document to finish clean recreation (has 500ms delay)
    const startRecreate = Date.now();
    while (offscreenState.createdCount < 2 && Date.now() - startRecreate < 2000) {
      await new Promise((r) => setTimeout(r, 20));
    }

    // Offscreen document must have been closed and recreated
    expect(offscreenState.closedCount).toBeGreaterThanOrEqual(1);
    expect(offscreenState.createdCount).toBeGreaterThanOrEqual(2);

    // Switch offscreen back to healthy for job 2
    offscreenState.sendMessageBehavior = 'pong';
    // Trigger queue for job 2 (in case it was waiting during recreation)
    await processQueue();

    const status2 = await waitForJobTerminalStatus(job2Id);
    expect(status2).toBe('completed');
    await waitForRecovery(job1Id, errors);
    errors.mockRestore();
  });
});

  it('recreates the offscreen document when a job response channel closes unanswered', async () => {
    const errors = vi.spyOn(console, 'error').mockImplementation(() => {});
    const mockBlob = new Blob(['mock'], { type: 'image/png' });
    const job1Id = (await db.translationJobs.add({
      timestamp: Date.now(),
      status: 'queued',
      srcUrl: 'https://cdn.example.com/page_closed.webp',
      tabId: 11,
    })) as number;
    await db.images.add({ jobId: job1Id, rawImageBlob: mockBlob });
    const job2Id = (await db.translationJobs.add({
      timestamp: Date.now(),
      status: 'queued',
      srcUrl: 'https://cdn.example.com/page_after.webp',
      tabId: 11,
    })) as number;
    await db.images.add({ jobId: job2Id, rawImageBlob: mockBlob });

    offscreenState.sendMessageBehavior = 'channel-closed';
    await processQueue();

    expect(await waitForJobTerminalStatus(job1Id)).toBe('error');
    const startRecreate = Date.now();
    while (offscreenState.createdCount < 2 && Date.now() - startRecreate < 2000) {
      await new Promise((r) => setTimeout(r, 20));
    }
    expect(offscreenState.closedCount).toBeGreaterThanOrEqual(1);
    expect(offscreenState.createdCount).toBeGreaterThanOrEqual(2);

    await processQueue();
    expect(await waitForJobTerminalStatus(job2Id)).toBe('completed');
    await waitForRecovery(job1Id, errors);
    errors.mockRestore();
  });

  it('gives up the waiting pages, with the reason, when the engine goes down twice in a row', async () => {
    const errors = vi.spyOn(console, 'error').mockImplementation(() => {});
    const add = async (n: number): Promise<number> => {
      const id = (await db.translationJobs.add({ timestamp: Date.now() + n, status: 'queued', srcUrl: `https://cdn.example.com/low_${n}.webp`, tabId: 11 })) as number;
      await db.images.add({ jobId: id, rawImageBlob: new Blob(['mock'], { type: 'image/png' }) });
      return id;
    };
    const ids = [await add(1), await add(2), await add(3), await add(4), await add(5)];
    offscreenState.sendMessageBehavior = 'channel-closed';
    offscreenState.closedJobs = 99;
    await processQueue();
    for (const id of ids) expect(await waitForJobTerminalStatus(id)).toBe('error');
    await waitForRecovery(ids[1], errors);
    expect(offscreenState.jobMessageCount).toBe(2);
    const told = (chrome.tabs.sendMessage as any).mock.calls.map(([, message]: any[]) => message).filter((m: any) => m.type === 'TRANSLATION_ERROR');
    expect(told.map((m: any) => m.payload.originalUrl).sort()).toEqual([1, 2, 3, 4, 5].map((n) => `https://cdn.example.com/low_${n}.webp`));
    expect(told.every((m: any) => m.payload.error === ENGINE_DOWN_ERROR)).toBe(true);

    // Memory is free again: the next click works, and one crash later no longer stops the queue.
    offscreenState.closedJobs = 0;
    const again = await add(6);
    await processQueue();
    expect(await waitForJobTerminalStatus(again)).toBe('completed');
    offscreenState.closedJobs = offscreenState.jobMessageCount + 1;
    const [seventh, eighth] = [await add(7), await add(8)];
    await processQueue();
    expect(await waitForJobTerminalStatus(seventh)).toBe('error');
    expect(await waitForJobTerminalStatus(eighth)).toBe('completed');
    await waitForRecovery(seventh, errors);
    errors.mockRestore();
  });

  it('reads a page blob: image through the tab that shows it', async () => {
    const pageBlobUrl = 'blob:https://reader.example.com/0f1e2d3c-page';
    const jobId = (await db.translationJobs.add({
      timestamp: Date.now(),
      status: 'queued',
      srcUrl: pageBlobUrl,
      tabId: 12,
    })) as number;
    const tabsSendMessage = vi.mocked((globalThis as any).chrome.tabs.sendMessage);
    tabsSendMessage.mockImplementation(async (_tabId: number, message: any) =>
      message?.type === 'READ_PAGE_IMAGE'
        ? { status: 'success', dataUrl: 'data:image/png;base64,iVBORw0KGgo=' }
        : undefined
    );
    offscreenState.sendMessageBehavior = 'pong';

    await processQueue();

    expect(await waitForJobTerminalStatus(jobId)).toBe('completed');
    expect(tabsSendMessage).toHaveBeenCalledWith(12, expect.objectContaining({
      type: 'READ_PAGE_IMAGE',
      payload: { url: pageBlobUrl },
    }));
    const stored = await db.images.where('jobId').equals(jobId).first();
    expect(stored?.rawImageBlob).toBeTruthy();
  });

  it('sends a picture of a strip along with its place, and hands its neighbours over once downloaded', async () => {
    const upper = 'https://cdn.example.com/strip_1.webp', lower = 'https://cdn.example.com/strip_2.webp';
    const download = vi.spyOn(globalThis, 'fetch').mockImplementation(async (url) => new Response(new Blob([String(url)])));
    const jobs: any[] = [];
    const send = vi.mocked((globalThis as any).chrome.runtime.sendMessage), usual = send.getMockImplementation();
    send.mockImplementation((message: any, ...rest: any[]) => { if (message.type === 'PROCESS_JOB') jobs.push(message.payload); return (usual as any)?.(message, ...rest); });
    offscreenState.sendMessageBehavior = 'pong';

    await queueTranslation(upper, 12, false, undefined, false, { below: lower, above: 'javascript:alert(1)' });
    const job = await db.translationJobs.where('srcUrl').equals(upper).first();
    expect([job?.above, job?.below]).toEqual([undefined, lower]);
    expect(await waitForJobTerminalStatus(job!.id!)).toBe('completed');
    expect(jobs[0].strip).toEqual({ url: upper, above: undefined, below: lower });

    // The next page of the strip takes the picture that is already here.
    await queueTranslation(lower, 12, false, undefined, false, { above: upper });
    expect(await waitForJobTerminalStatus((await db.translationJobs.where('srcUrl').equals(lower).first())!.id!)).toBe('completed');
    expect(download.mock.calls.map(([url]) => String(url)).sort()).toEqual([upper, lower]);
    download.mockRestore();
    send.mockImplementation(usual as any);
  });

  it('keeps a live offscreen document when a job merely ran out of budget', async () => {
    const mockBlob = new Blob(['mock'], { type: 'image/png' });
    const jobId = (await db.translationJobs.add({
      timestamp: Date.now(),
      status: 'queued',
      srcUrl: 'https://cdn.example.com/page_slow.webp',
      tabId: 11,
    })) as number;
    await db.images.add({ jobId, rawImageBlob: mockBlob });

    // The document answers its ping, so it is alive: only the wait budget was exceeded.
    offscreenState.sendMessageBehavior = 'gpu-crash';
    offscreenState.pingBehavior = 'pong';
    offscreenState.customError = 'Message PROCESS_JOB to offscreen timed out after 60000ms';

    await processQueue();
    expect(await waitForJobTerminalStatus(jobId)).toBe('error');

    // Tearing it down here would discard a partially downloaded model and restart the download.
    expect(offscreenState.closedCount).toBe(0);
  });

describe('queue capacity limit', () => {
  it('lets the page being read in ahead of the ones left behind, and says which of those are put off', async () => {
    const now = Date.now(), page = (n: number) => `blob:https://reader.example/${n}`;
    const running = await db.translationJobs.add({ timestamp: now, status: 'processing', srcUrl: page(0), tabId: 5 } as any); // keeps the queue waiting
    for (let n = 1; n <= 6; n++) await db.translationJobs.add({ timestamp: now, status: 'queued', srcUrl: page(n), tabId: 5, priority: n } as any);

    expect((await queueTranslation(page(7), 5, false, 3)).status).toBe('queued'); // four are at least as urgent
    expect((await queueTranslation(page(8), 5, false, 100)).status).toBe('queued');
    const left = (await db.translationJobs.where('status').equals('queued').toArray()).map(({ srcUrl }) => srcUrl);
    expect(left).toEqual([3, 4, 5, 6, 7, 8].map(page));
    expect((globalThis as any).chrome.tabs.sendMessage).toHaveBeenCalledWith(5, { type: 'PAGES_PUT_OFF', urls: [page(1)] });
    expect((globalThis as any).chrome.tabs.sendMessage).toHaveBeenCalledWith(5, { type: 'PAGES_PUT_OFF', urls: [page(2)] });
    await db.translationJobs.delete(running as number);
  });

  it('rejects additional requests when the queue reaches configured maximum capacity', async () => {
    // Set popupState concurrency to 8 (Koharu surgery: settings below the look-ahead floor of 6 rise to it)
    (globalThis as any).chrome.storage.local.get.mockResolvedValue({
      popupState: { concurrency: 8 },
    });

    // Seed 1 active job to keep the offscreen pipeline busy so queued jobs are not drained
    await db.translationJobs.add({
      timestamp: Date.now(),
      status: 'processing',
      srcUrl: 'https://cdn.example.com/active.webp',
      tabId: 1,
    });

    // Seed 2 queued jobs
    await db.translationJobs.add({
      timestamp: Date.now(),
      status: 'queued',
      srcUrl: 'https://cdn.example.com/q1.webp',
      tabId: 1,
    });
    for (let n = 2; n <= 8; n++) {
      await db.translationJobs.add({
        timestamp: Date.now(),
        status: 'queued',
        srcUrl: `https://cdn.example.com/q${n === 3 ? 'x' : n}.webp`,
        tabId: 1,
      });
    }

    // Try to queue a 9th job
    await queueTranslation('https://cdn.example.com/q3.webp', 1);

    // 3rd job must not be added to the queue
    const count = await db.translationJobs.where('srcUrl').equals('https://cdn.example.com/q3.webp').count();
    expect(count).toBe(0);

    // Tab should receive TRANSLATION_ERROR explaining queue is full
    const sendMessage = vi.mocked((globalThis as any).chrome.tabs.sendMessage);
    expect(sendMessage).toHaveBeenCalledWith(1, {
      type: 'TRANSLATION_ERROR',
      payload: {
        originalUrl: 'https://cdn.example.com/q3.webp',
        error: expect.stringContaining('full'),
      },
    });
  });

  it('never re-queues a duplicate while the existing job is only queued, however long it has waited', async () => {
    // A queued job can legitimately wait minutes behind an active job (e.g. a
    // first-run model download); the duplicate guard must not treat its age as
    // staleness and insert a second pipeline run for the same URL.
    await db.translationJobs.add({
      timestamp: Date.now() - 10 * 60 * 1000,
      status: 'queued',
      srcUrl: 'https://cdn.example.com/waiting.webp',
      tabId: 1,
    });

    await queueTranslation('https://cdn.example.com/waiting.webp', 1);

    const count = await db.translationJobs
      .where('srcUrl')
      .equals('https://cdn.example.com/waiting.webp')
      .count();
    expect(count).toBe(1);
  });

  it("keeps another job's progress out of this job's wait", async () => {
    // Progress is recorded per job. Without that, a busy job B refreshed the shared stamp and kept a
    // dead job A alive until the overall ceiling, which is the mirror image of the false stall.
    vi.useFakeTimers();
    offscreenState.sendMessageBehavior = 'hang';
    noteJobActivity(1, Date.now() - 5 * 60 * 1000);

    const pending = sendMessageToOffscreen({ type: 'PROCESS_JOB', payload: { jobId: 1 } }, 60 * 1000, {
      stallTimeoutMs: JOB_STALL_TIMEOUT_MS,
      maxTotalMs: MAX_JOB_WAIT_MS,
      readActivityAt: () => jobActivityAtFor(1),
    });

    // Job 2 chatters throughout, through both the per-job path and the global stamp.
    const churn = setInterval(() => {
      noteJobActivity(2);
      noteOffscreenActivity();
    }, 5000);

    const expectation = expect(pending).rejects.toThrow(/made no progress/);
    await vi.advanceTimersByTimeAsync(90_000);
    clearInterval(churn);
    await expectation;
  });

  it('keeps a job alive for as long as it reports its own progress', async () => {
    vi.useFakeTimers();
    offscreenState.sendMessageBehavior = 'hang';
    noteJobActivity(7);

    const pending = sendMessageToOffscreen({ type: 'PROCESS_JOB', payload: { jobId: 7 } }, 60 * 1000, {
      stallTimeoutMs: JOB_STALL_TIMEOUT_MS,
      maxTotalMs: MAX_JOB_WAIT_MS,
      readActivityAt: () => jobActivityAtFor(7),
    });

    // What the offscreen heartbeat does every 20s while the pipeline works.
    const heartbeat = setInterval(() => noteJobActivity(7), 20_000);
    const expectation = expect(pending).rejects.toThrow(/wait ceiling/);
    await vi.advanceTimersByTimeAsync(MAX_JOB_WAIT_MS + 10_000);
    clearInterval(heartbeat);
    await expectation;
  });
});
