import 'fake-indexeddb/auto';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

/** The offscreen document: pages it was given, answered when the test says so. */
const document = vi.hoisted(() => {
  const state = { given: new Map<number, (reply: any, error?: string) => void>(), order: [] as number[], exists: false, created: 0, listeners: [] as any[] };
  const listener = { addListener: vi.fn((added: any) => { state.listeners.push(added); }) };
  const other = { addListener: vi.fn() };
  const lost = 'A listener indicated an asynchronous response by returning true, but the message channel closed before a response was received';
  (globalThis as any).chrome = {
    contextMenus: { removeAll: vi.fn(), create: vi.fn(), onClicked: other },
    storage: { local: { get: vi.fn(async () => ({})), set: vi.fn(async () => undefined) } },
    tabs: { sendMessage: vi.fn(() => Promise.resolve()) },
    offscreen: {
      Reason: { WORKERS: 'WORKERS' },
      hasDocument: vi.fn(async () => state.exists),
      createDocument: vi.fn(async () => { state.exists = true; state.created++; }),
      closeDocument: vi.fn(async () => {
        state.exists = false;
        for (const answer of [...state.given.values()]) answer(undefined, lost);
      }),
    },
    runtime: {
      onMessage: listener, onStartup: other, onInstalled: other,
      sendMessage: vi.fn((message: any, callback?: (reply: any) => void) => {
        if (message.type !== 'PROCESS_JOB') return Promise.resolve();
        const id = message.payload.jobId as number;
        state.order.push(id);
        state.given.set(id, (reply, error) => {
          state.given.delete(id);
          (globalThis as any).chrome.runtime.lastError = error ? { message: error } : undefined;
          callback!(reply);
          (globalThis as any).chrome.runtime.lastError = undefined;
        });
      }),
    },
  };
  return state;
});

import { processQueue } from './index';
import { db } from '../db';

const success = { status: 'success', bakedBase64: 'data:image/png;base64,AA==' };
const add = async (n: number): Promise<number> => {
  const id = await db.translationJobs.add({ timestamp: n, status: 'queued', srcUrl: `https://reader.example/${n}.png`, tabId: 3, priority: 100 - n } as any) as number;
  await db.images.add({ jobId: id, rawImageBlob: new Blob(['page'], { type: 'image/png' }) } as any);
  return id;
};
/** What the document says once only the translator is still at work on a page. */
const modelsFree = (jobId: number) => { for (const tell of document.listeners) tell({ type: 'JOB_MODELS_FREE', target: 'background', source: 'offscreen', payload: { jobId } }, {}, vi.fn()); };
const statusOf = async (id: number) => (await db.translationJobs.get(id))?.status;
const given = (...ids: number[]) => vi.waitFor(() => expect(document.order).toEqual(ids), { timeout: 3000 });
const settle = () => new Promise((resolve) => setTimeout(resolve, 60));

describe('pages that overlap', () => {
  let quiet: { mockRestore(): void }[];
  beforeEach(async () => {
    quiet = [vi.spyOn(console, 'error').mockImplementation(() => {}), vi.spyOn(console, 'warn').mockImplementation(() => {})];
    await db.translationJobs.clear();
    await db.images.clear();
    document.given.clear();
    document.order.length = 0;
    document.created = 0;
    vi.mocked((globalThis as any).chrome.tabs.sendMessage).mockClear();
  });
  afterEach(() => { for (const spy of quiet) spy.mockRestore(); });

  it('start one after another as the models become free, three at the most', async () => {
    const [a, b, c, d] = [await add(1), await add(2), await add(3), await add(4)];
    await processQueue();
    await given(a);
    await processQueue();
    await settle();
    expect(document.order).toEqual([a]); // the models are at work on it

    modelsFree(a);
    await given(a, b);
    modelsFree(b);
    await given(a, b, c);
    modelsFree(c);
    await settle();
    expect(document.order).toEqual([a, b, c]);

    document.given.get(b)!(success); // a page may be ready before the one in front of it
    await given(a, b, c, d);
    for (const id of [a, c, d]) document.given.get(id)!(success);
    for (const id of [a, b, c, d]) await vi.waitFor(async () => expect(await statusOf(id)).toBe('completed'));
  });

  it('are translated anew when another page takes the document down', async () => {
    const [a, b, c] = [await add(1), await add(2), await add(3)];
    await processQueue();
    await given(a);
    modelsFree(a);
    await given(a, b);
    const before = document.created;
    document.given.get(b)!({ status: 'error', error: 'device lost' });
    await given(a, b, a); // the one that only waited for its translation, in the new document
    expect(await statusOf(b)).toBe('error');
    expect(document.created).toBe(before + 1);
    document.given.get(a)!(success);
    await given(a, b, a, c);
    document.given.get(c)!(success);
    for (const id of [a, c]) await vi.waitFor(async () => expect(await statusOf(id)).toBe('completed'));

    const told = vi.mocked((globalThis as any).chrome.tabs.sendMessage).mock.calls.map(([, message]: any[]) => message);
    expect(told.filter((m: any) => m.type === 'TRANSLATION_ERROR').map((m: any) => m.payload.originalUrl)).toEqual(['https://reader.example/2.png']);
    expect(told.filter((m: any) => m.type === 'IMAGE_TRANSLATED').map((m: any) => m.payload.jobId)).toEqual([a, c]);
  });

  it('are given up when it happens to the same page again', async () => {
    const a = await add(1);
    await processQueue();
    for (const turn of [1, 2]) {
      await given(...Array(turn).fill(a));
      modelsFree(a);
      await settle();
      document.given.get(a)!(undefined, 'the message channel closed before a response was received');
    }
    await vi.waitFor(async () => expect(await statusOf(a)).toBe('error'), { timeout: 3000 });
    await new Promise((resolve) => setTimeout(resolve, 700)); // the document is being replaced
  });
});
