// @vitest-environment jsdom
import 'fake-indexeddb/auto';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { PopupState } from '../shared/types';
import { DEFAULT_POPUP_STATE } from '../shared/types';
import { STORAGE_KEYS } from '../shared/constants';
import { db } from '../db';
import { PopupApp } from './index';

const PAGE = 'https://www.comics.example/chapter-1';
const pages = [
  { id: '1', url: 'https://x.example/1.jpg', width: 800, height: 1200, top: 0, isTranslated: false },
  { id: '2', url: 'https://x.example/2.jpg', width: 800, height: 1200, top: 1, isTranslated: true, translatedUrl: 'blob:2' },
  { id: '3', url: 'https://x.example/3.jpg', width: 800, height: 1200, top: 2, isTranslated: false },
];
type Message = { type: string; payload?: any };
let root: Root;
let saved: PopupState;
let listeners: Set<(m: Message) => void>;
let answers: Record<string, (payload: any) => unknown>;
let sent: Message[];
let toPage: Message[];
let reachable: boolean;

const settle = (ms = 0) => act(async () => { await new Promise((r) => setTimeout(r, ms)); });
const button = (text: string | RegExp) => {
  const found = [...document.querySelectorAll<HTMLButtonElement>('button')].find((b) => (typeof text === 'string' ? (b.getAttribute('aria-label') ?? b.textContent) === text || b.textContent === text : text.test(b.getAttribute('aria-label') ?? b.textContent ?? '')));
  if (!found) throw new Error(`no button ${text}; there are: ${[...document.querySelectorAll('button')].map((b) => b.getAttribute('aria-label') ?? b.textContent).join(' | ')}`);
  return found;
};
const press = async (text: string | RegExp) => { await act(async () => { button(text).click(); }); await settle(); };
const type = async (label: RegExp, value: string) => {
  const box = [...document.querySelectorAll<HTMLInputElement>('input, textarea, select')].find((i) => label.test(i.getAttribute('aria-label') ?? i.closest('label')?.textContent ?? ''));
  if (!box) throw new Error(`no field ${label}`);
  const proto = box instanceof HTMLSelectElement ? HTMLSelectElement : box instanceof HTMLTextAreaElement ? HTMLTextAreaElement : HTMLInputElement;
  await act(async () => { Object.getOwnPropertyDescriptor(proto.prototype, 'value')!.set!.call(box, value); box.dispatchEvent(new Event(box instanceof HTMLSelectElement ? 'change' : 'input', { bubbles: true })); });
};
const open = async (state: Partial<PopupState> = {}, tab?: string) => {
  saved = { ...DEFAULT_POPUP_STATE, ...state };
  document.body.innerHTML = '<div id="app"></div>';
  root = createRoot(document.getElementById('app')!);
  await act(async () => { root.render(<PopupApp />); });
  await settle(5);
  if (tab) await press(tab);
};

beforeEach(async () => {
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true);
  vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new Error('engine is not running')));
  window.close = vi.fn();
  URL.createObjectURL = vi.fn(() => 'blob:history'); URL.revokeObjectURL = vi.fn();
  listeners = new Set(); sent = []; toPage = []; reachable = true;
  answers = {
    GET_POPUP_STATE: () => saved, CHECK_WEBGPU_SUPPORT: () => ({ status: 'success', supported: true }), GET_ACTIVE_DOWNLOADS: () => ({ downloads: {} }),
    GET_MODEL_STATUSES: () => ({ status: 'success', statuses: { 'lama-koharu': true, 'bubble-yolo': true, oneocr: true }, downloads: {} }),
    GET_QUEUE_STATUS: () => ({ status: 'success', jobs: [] }),
  };
  vi.stubGlobal('chrome', {
    runtime: {
      sendMessage: vi.fn(async (m: Message) => { sent.push(m); return answers[m.type]?.(m.payload); }),
      onMessage: { addListener: (l: any) => listeners.add(l), removeListener: (l: any) => listeners.delete(l) }, getManifest: () => ({ version: '1.0.0' }),
    },
    tabs: {
      query: vi.fn(async () => [{ id: 7, url: PAGE }]), reload: vi.fn(),
      sendMessage: vi.fn(async (_id: number, m: Message) => {
        if (!reachable) throw new Error('Could not establish connection. Receiving end does not exist.');
        toPage.push(m);
        return m.type === 'GET_CHAPTER_ZIP_STATUS' ? { total: 1 } : { status: 'success', pages };
      }),
    },
    storage: { local: { get: vi.fn(async () => ({})), set: vi.fn(async (v: any) => { saved = v[STORAGE_KEYS.POPUP_STATE]; }) }, onChanged: { addListener: vi.fn(), removeListener: vi.fn() } },
  });
  await Promise.all(db.tables.map((t) => t.clear()));
});
afterEach(async () => { await act(async () => root.unmount()); vi.unstubAllGlobals(); });

describe('This page', () => {
  it('switches the site off and on again, also when a wider rule covers it', async () => {
    await open({ disabledDomains: ['other.example'] });
    await press('Turn off for this site');
    expect(saved.disabledDomains).toHaveLength(2);
    expect(button(/Read the whole chapter/).disabled).toBe(true);
    await press('Turn on for this site');
    expect(saved.disabledDomains).toEqual(['other.example']);
    expect(button(/Read the whole chapter/).disabled).toBe(false);
  });

  it('opens the reader on the page and closes itself', async () => {
    await open();
    await press(/^Read the whole chapter/);
    expect(toPage.map((m) => m.type)).toContain('OPEN_CHAPTER_READER');
    expect(window.close).toHaveBeenCalled();
  });

  it('offers a reload when the page was open before the extension', async () => {
    reachable = false;
    await open();
    expect(button(/Read the whole chapter/).disabled).toBe(true);
    await press('Reload page');
    expect(chrome.tabs.reload).toHaveBeenCalledWith(7);
  });

  it('says how to start the engine when it does not answer', async () => {
    await open();
    expect(document.body.textContent).toContain('start-engine.cmd');
  });
});

describe('Chapter', () => {
  it('translates only the chosen pages that still need it, and shows which were refused', async () => {
    answers.BATCH_QUEUE_TRANSLATIONS = () => ({ status: 'success', queuedUrls: [pages[0].url], rejected: [{ url: pages[2].url, error: 'Translation queue is full. Please wait for current images to finish.' }] });
    await open({}, 'Chapter');
    expect(document.querySelectorAll('.thumb')).toHaveLength(3);
    await press('Translate 2 pages');
    expect(sent.find((m) => m.type === 'BATCH_QUEUE_TRANSLATIONS')).toEqual({ type: 'BATCH_QUEUE_TRANSLATIONS', payload: { urls: [pages[0].url, pages[2].url] }, tabId: 7 });
    expect(document.body.textContent).toContain('Added 1 of 2 pages. The queue is full');
    expect([...document.querySelectorAll('.thumb .state')].map((s) => s.textContent)).toEqual(['Waiting', 'Done', 'Failed']);
  });

  it('leaves out pages the user unticks, and reads the rest', async () => {
    await open({}, 'Chapter');
    await press(/^Page 1/);
    expect(button('Translate 1 page')).toBeTruthy();
    await press('Read 2 pages');
    expect(toPage.at(-1)!.payload.pages.map((p: any) => p.url)).toEqual([pages[1].url, pages[2].url]);
  });

  it('looks at the page again when a job ends', async () => {
    await open({}, 'Chapter');
    const scans = () => toPage.filter((m) => m.type === 'SCAN_CHAPTER_PAGES').length;
    const before = scans();
    await act(async () => { listeners.forEach((l) => l({ type: 'JOB_STATUS_CHANGED' })); });
    await settle(500);
    expect(scans()).toBe(before + 1);
  });

  it('lists finished pages of earlier days, without those that have no picture', async () => {
    const id = (await db.translationJobs.add({ timestamp: 2, status: 'completed', srcUrl: 'https://x.example/old.jpg' })) as number;
    await db.translationJobs.add({ timestamp: 1, status: 'error', srcUrl: 'https://x.example/broken.jpg' });
    await db.images.add({ jobId: id, rawImageBlob: new Blob(['a']), bakedImageBlob: new Blob(['b']) });
    await open({}, 'Chapter');
    await press('Translated before');
    await settle(20);
    expect(document.querySelectorAll('.thumb')).toHaveLength(1);
    await press('Read 1 page');
    expect(toPage.at(-1)!.payload.pages[0]).toMatchObject({ jobId: id, isTranslated: true });
  });
});

describe('Settings', () => {
  const api = { id: 'api-1', provider: 'deepl' as const, modelName: 'DeepL Free', apiKey: 'OLD-KEY:fx' };

  it('tries a new service, and uses it once it works', async () => {
    let works = false;
    answers.VALIDATE_CUSTOM_API = () => (works ? { status: 'success' } : { status: 'error', error: 'HTTP 403 Forbidden' });
    await open({}, 'Settings');
    await press(/^Translator/);
    await press('Add DeepL or another API');
    await press('Test and save');
    expect(document.querySelector('[role=alert]')!.textContent).toBe('Enter an API key.');
    await type(/API key/, 'NEW-KEY:fx');
    await press('Test and save');
    expect(document.querySelector('[role=alert]')!.textContent).toContain('rejected this key');
    expect(saved.customApis).toHaveLength(0);
    works = true;
    await press('Test and save');
    expect(saved.customApis[0]).toMatchObject({ provider: 'deepl', modelName: 'DeepL Free', apiKey: 'NEW-KEY:fx' });
    expect(saved.activeEngineId).toBe(saved.customApis[0].id);
  });

  it('never puts the saved key on the page, and keeps it when the field stays empty', async () => {
    answers.VALIDATE_CUSTOM_API = () => ({ status: 'success' });
    await open({ customApis: [api], activeEngineId: 'api-1' }, 'Settings');
    await press(/^Translator/);
    await press('Edit DeepL Free');
    expect(document.body.innerHTML).not.toContain('OLD-KEY');
    expect([...document.querySelectorAll('input')].some((i) => i.value.includes('OLD-KEY'))).toBe(false);
    await press('Test and save');
    expect(saved.customApis).toEqual([api]);
  });

  it('asks before it removes a service, then goes back to Google', async () => {
    await open({ customApis: [api], activeEngineId: 'api-1', fallbackChain: ['gg-translate'] }, 'Settings');
    await press(/^Translator/);
    await press('Remove DeepL Free');
    expect(saved.customApis).toHaveLength(1);
    await press('Remove');
    expect(saved).toMatchObject({ customApis: [], activeEngineId: 'gg-translate' });
  });

  it('downloads a model once, follows its progress, and lets it be chosen when it is there', async () => {
    answers.START_MODEL_DOWNLOAD = () => ({ status: 'success' });
    await open({}, 'Settings');
    await press(/^Text removal/);
    const choice = () => [...document.querySelectorAll<HTMLButtonElement>('[role=radio]')].find((r) => r.textContent!.includes('AOT-GAN'))!;
    expect(choice().disabled).toBe(true);
    await press('Download AOT-GAN');
    expect(sent.filter((m) => m.type === 'START_MODEL_DOWNLOAD')).toEqual([expect.objectContaining({ payload: { modelId: 'aotgan', category: 'inpaint' } })]);
    await act(async () => { listeners.forEach((l) => l({ type: 'MODEL_DOWNLOAD_PROGRESS', payload: { modelId: 'aotgan', progress: 0.4, status: 'downloading' } })); });
    expect(choice().textContent).toContain('Downloading 40%');
    await act(async () => { listeners.forEach((l) => l({ type: 'MODEL_DOWNLOAD_PROGRESS', payload: { modelId: 'aotgan', progress: 1, status: 'ready' } })); });
    await act(async () => { choice().click(); });
    expect(saved.activeInpaintId).toBe('aotgan');
  });

  it('puts a choice whose files are gone back to the default', async () => {
    answers.GET_MODEL_STATUSES = () => ({ status: 'success', statuses: { oneocr: true, 'lama-koharu': true, 'bubble-yolo': true }, downloads: {} });
    await open({ activeInpaintId: 'aotgan', activeColorId: 'manga-colorization-v2' }, 'Settings');
    expect(saved).toMatchObject({ activeInpaintId: 'simple', activeColorId: 'none', activeOcrId: DEFAULT_POPUP_STATE.activeOcrId });
  });

  it('builds a chain of other translators without repeating one', async () => {
    await open({ customApis: [api], activeEngineId: 'api-1' }, 'Settings');
    await press(/^If the translator fails/);
    await press('Add a backup');
    expect(saved.fallbackChain).toEqual(['gg-translate']);
    expect(button('No other translators to add').disabled).toBe(true);
    await press('Remove backup 1');
    expect(saved.fallbackChain).toEqual([]);
  });

  it('keeps names, site rules and the advice to the AI', async () => {
    await open({}, 'Settings');
    await press(/^Glossary/);
    await type(/Original/, '先輩'); await type(/Translation/, 'Senpai');
    await press('Add to glossary');
    expect(saved).toMatchObject({ glossaryEnabled: true, glossaryEntries: [{ source: '先輩', target: 'Senpai' }] });
    await press('Back to Settings');
    await press(/^Sites/);
    await type(/Site to turn off/, 'https://WWW.Off.example/abc');
    await press('Add');
    expect(saved.disabledDomains).toHaveLength(1);
    expect(saved.disabledDomains[0]).toContain('off.example');
    await type(/^Site$/, 'on.example'); await type(/CSS selector/, 'img[');
    expect(document.querySelector('[role=alert]')!.textContent).toContain('not valid');
    await type(/CSS selector/, '#doc img');
    await press('Save');
    expect(saved.siteRules).toEqual([{ domain: 'on.example', selector: '#doc img', enabled: true }]);
    await press('Back to Settings');
    await press(/^Instructions for AI/);
    await press('Add: Keep -san, -kun');
    expect(saved.customPrompt).toContain('honorifics');
  });

  it('changes one graphics card switch without losing the others', async () => {
    await open({}, 'Settings');
    await press(/^Graphics card/);
    await press('Use the card for: Text recognition');
    expect(saved.webgpuOverrides).toEqual({ ...DEFAULT_POPUP_STATE.webgpuOverrides, ocr: false });
  });

  it('opens a screen at its top and goes back to where the list was', async () => {
    await open({}, 'Settings');
    const main = document.querySelector('main')!;
    main.scrollTop = 240;
    await press(/^Translator/);
    expect(main.scrollTop).toBe(0);
    await press('Back to Settings');
    expect(main.scrollTop).toBe(240);
  });

  it('leaves a screen with Escape', async () => {
    await open({}, 'Settings');
    await press(/^Keyboard shortcuts/);
    await act(async () => { window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' })); });
    expect(button(/^Translator/)).toBeTruthy();
  });
});
