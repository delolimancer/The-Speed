import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { ScannedPageImage } from '../content/scanner';
import type { ChapterReaderPage } from '../content/ChapterReaderModal';
import type { ChapterImageRecord, ChapterZipStatus } from '../content/chapterZip';
import { db } from '../db';
import { askPage, type ActivePage } from './activeTab';
import { APP_NAME } from '../shared/brand';
import { plural } from '../shared/plural';
import { explain } from './labels';
import { Segments } from './ui';

type Status = NonNullable<ChapterReaderPage['status']>;
/** One picture of the grid: from the page being read, or one translated earlier. */
export interface Picture { id: string; url: string; thumb: string; translatedUrl?: string; isTranslated: boolean; status: Status; width: number; height: number; jobId?: number }

const POLL_MS = 2000;
/** A finished page is announced a moment before the web page shows it. */
const SHOWN_MS = 400;
const HISTORY_LENGTH = 60;
const STATE_TEXT: Partial<Record<Status, string>> = { completed: 'Done', queued: 'Waiting', processing: 'Translating', error: 'Failed' };

const fromScan = (pages: ScannedPageImage[]): Picture[] => pages.map((p) => ({
  id: `page:${p.url}`, url: p.url, thumb: p.translatedUrl || p.url, translatedUrl: p.translatedUrl, isTranslated: p.isTranslated,
  status: p.isTranslated ? 'completed' : 'idle', width: p.width, height: p.height,
}));

/**
 * Reads the pages translated last from the database.
 *
 * @param keep - Receives every object URL made, for the caller to revoke.
 * @returns Newest first.
 */
async function readHistory(keep: (url: string) => string): Promise<Picture[]> {
  const jobs = await db.translationJobs.orderBy('timestamp').reverse().limit(HISTORY_LENGTH).toArray();
  const images = await db.images.where('jobId').anyOf(jobs.flatMap((j) => (j.id === undefined ? [] : [j.id]))).toArray();
  const byJob = new Map(images.map((i) => [i.jobId, i]));
  return jobs.flatMap((job) => {
    const image = job.id === undefined ? undefined : byJob.get(job.id);
    if (!image?.bakedImageBlob) return [];
    const translatedUrl = keep(URL.createObjectURL(image.bakedImageBlob));
    return [{ id: `history:${job.id}`, url: job.srcUrl || translatedUrl, thumb: translatedUrl, translatedUrl, isTranslated: true, status: 'completed' as const, width: 800, height: 1200, jobId: job.id }];
  });
}

/** Every picture of the chapter at once: choose, translate, read, download. Also the pages translated before. */
export default function ChapterTab({ idle, page }: { idle: boolean; page: ActivePage }) {
  const [source, setSource] = useState<'page' | 'history'>('page');
  const [found, setFound] = useState<Picture[] | null>(null);
  const [history, setHistory] = useState<Picture[] | null>(null);
  const [left, setLeft] = useState<ReadonlySet<string>>(new Set());
  const [queue, setQueue] = useState<ReadonlyMap<string, Status>>(new Map());
  const [busy, setBusy] = useState<'scan' | 'send' | 'zip' | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  const urls = useRef<string[]>([]);
  const here = useRef(true);
  const tabId = page.id;
  const usable = !idle && page.reach === 'ok' && tabId !== undefined;

  useEffect(() => {
    here.current = true;
    return () => { here.current = false; urls.current.splice(0).forEach((u) => URL.revokeObjectURL(u)); };
  }, []);

  const scan = useCallback(async (whole = false) => {
    if (tabId === undefined) return;
    const r = await askPage<{ status: string; pages?: ScannedPageImage[]; error?: string }>(tabId, whole ? 'FAST_SCROLL_PRELOAD' : 'SCAN_CHAPTER_PAGES');
    if (r?.status !== 'success' || !Array.isArray(r.pages)) throw new Error(r?.error);
    if (here.current) setFound(fromScan(r.pages));
  }, [tabId]);

  const loadHistory = useCallback(async () => {
    const list = await readHistory((u) => { urls.current.push(u); return u; }).catch((error) => { console.warn('[Popup] History could not be read:', error); return []; });
    if (here.current) setHistory(list);
  }, []);

  useEffect(() => {
    if (!usable) return;
    const quietly = () => scan().catch((error) => console.warn('[Popup] Scan failed:', error));
    const poll = async () => {
      const r = await chrome.runtime.sendMessage({ type: 'GET_QUEUE_STATUS' }).catch(() => null);
      if (!here.current || r?.status !== 'success' || !Array.isArray(r.jobs)) return;
      setQueue(new Map((r.jobs as { srcUrl?: string; status: string }[]).flatMap((j) => (j.srcUrl ? [[j.srcUrl, (j.status === 'downloading' ? 'processing' : j.status) as Status] as const] : []))));
    };
    let settle: ReturnType<typeof setTimeout> | undefined;
    const onMessage = (m: { type?: string }) => {
      if (m.type !== 'JOB_STATUS_CHANGED') return;
      clearTimeout(settle);
      settle = setTimeout(() => { void poll(); void quietly(); }, SHOWN_MS);
    };
    chrome.runtime.onMessage.addListener(onMessage);
    void quietly();
    void poll();
    const timer = setInterval(poll, POLL_MS);
    return () => { clearInterval(timer); clearTimeout(settle); chrome.runtime.onMessage.removeListener(onMessage); };
  }, [usable, scan]);

  const pictures = useMemo(() => {
    const list = (source === 'page' ? found : history) ?? [];
    return source === 'history' ? list : list.map((p) => (p.isTranslated ? p : { ...p, status: queue.get(p.url) ?? p.status }));
  }, [source, found, history, queue]);
  const chosen = pictures.filter((p) => !left.has(p.id));
  const waiting = chosen.filter((p) => !p.isTranslated && p.status !== 'queued' && p.status !== 'processing');
  const finished = chosen.filter((p) => p.translatedUrl);

  const run = async (kind: 'scan' | 'send' | 'zip', work: () => Promise<string | null>) => {
    if (busy) return;
    setBusy(kind); setMessage(null);
    const text = await work().catch((error) => explain(error instanceof Error ? error.message : String(error)));
    if (here.current) { setBusy(null); setMessage(text); }
  };

  const translate = () => run('send', async () => {
    const wanted = waiting.map((p) => p.url);
    const r = await chrome.runtime.sendMessage({ type: 'BATCH_QUEUE_TRANSLATIONS', payload: { urls: wanted }, tabId });
    if (r?.status !== 'success') return explain(r?.error);
    // The background says which pages it took: a full queue must not show the others as waiting.
    const refused = (r.rejected ?? []) as { url: string; error?: string }[];
    const taken: string[] = r.queuedUrls ?? wanted;
    if (here.current) setQueue((q) => new Map([...q, ...taken.map((u) => [u, 'queued'] as const), ...refused.map((x) => [x.url, 'error'] as const)]));
    return refused.length > 0 ? `Added ${taken.length} of ${plural(wanted.length, 'page')}. ${explain(refused[0].error)}` : null;
  });

  const read = () => run('send', async () => {
    const pages: ChapterReaderPage[] = chosen.map((p, i) => ({ id: p.id, url: p.url, width: p.width || 800, height: p.height || 1200, top: i * (p.height || 1200), isTranslated: p.isTranslated, translatedUrl: p.translatedUrl, jobId: p.jobId, status: p.status }));
    await askPage(tabId!, 'OPEN_CHAPTER_READER', { pages });
    window.close();
    return null;
  });

  const download = () => run('zip', async () => {
    const records: ChapterImageRecord[] = finished.map((p, i) => ({ originalUrl: p.url, translatedUrl: p.translatedUrl!, sourcePage: source === 'page' ? page.url : 'history', documentPath: null, documentY: i * 1000, sequence: i + 1 }));
    let result: ChapterZipStatus;
    if (source === 'page') result = await askPage(tabId!, 'EXPORT_CHAPTER_ZIP', { records });
    else {
      // The pictures of the history belong to the extension; a page may not open their addresses.
      const { createChapterExporter } = await import('../content/chapterZip');
      result = await createChapterExporter({ getRecords: () => records, getSourcePage: () => 'history', getTitle: () => 'history' }).exportChapter(records);
    }
    return result?.phase === 'error' ? explain(result.message) : `Downloaded ${result.included} of ${plural(result.total, 'page')}.`;
  });

  const flip = (id: string) => setLeft((l) => { const next = new Set(l); if (!next.delete(id)) next.add(id); return next; });
  const all = pictures.length > 0 && chosen.length === pictures.length;

  return (
    <div className="pad">
      <Segments wide label="Where the pages come from" value={source} options={[{ id: 'page', label: 'Open page' }, { id: 'history', label: 'Translated before' }]}
        onChange={(s) => { setSource(s); setMessage(null); if (s === 'history') void loadHistory(); }} />

      {source === 'page' && !usable && page.reach !== 'checking' ? (
        <div className="blank">{idle ? `${APP_NAME} is off on this site.` : page.reach === 'stale' ? `Reload this page, then open ${APP_NAME} again.` : 'Open a comic to see its pages here.'}</div>
      ) : pictures.length === 0 ? (
        <div className="blank">
          {source === 'history' ? (history ? 'Nothing translated yet.' : 'Loading…') : found ? 'No comic pages found here yet.' : 'Looking for pages…'}
          {source === 'page' && found ? <button type="button" className="btn small" disabled={busy !== null} onClick={() => run('scan', async () => { await scan(true); return null; })}>{busy === 'scan' ? 'Scrolling…' : 'Scroll through the page to find them'}</button> : null}
        </div>
      ) : (
        <>
          <div className="line">
            <label className="line grow"><input type="checkbox" checked={all} onChange={() => setLeft(all ? new Set(pictures.map((p) => p.id)) : new Set())} /> {chosen.length} of {pictures.length} selected</label>
            {source === 'page' ? <button type="button" className="link" title="Scrolls the site so that it loads every page" disabled={busy !== null} onClick={() => run('scan', async () => { await scan(true); return null; })}>{busy === 'scan' ? 'Scrolling…' : 'Find more pages'}</button> : null}
          </div>
          <div className="pages">
            {pictures.map((p, i) => (
              <button key={p.id} type="button" className="thumb" aria-pressed={!left.has(p.id)} aria-label={`Page ${i + 1}${STATE_TEXT[p.status] ? `, ${STATE_TEXT[p.status]}` : ''}`} onClick={() => flip(p.id)}>
                <img src={p.thumb} alt="" loading="lazy" />
                <span className="no">{i + 1}</span>
                {source === 'page' && STATE_TEXT[p.status] ? <span className={`state${p.status === 'error' ? ' fail' : p.status === 'completed' ? '' : ' wait'}`}>{STATE_TEXT[p.status]}</span> : null}
              </button>
            ))}
          </div>
          <div className="dock">
            {message ? <p className="quiet" role="status">{message}</p> : null}
            {source === 'page' ? (
              <button type="button" className="btn main" disabled={busy !== null || waiting.length === 0} onClick={translate}>
                {waiting.length > 0 ? `Translate ${plural(waiting.length, 'page')}` : chosen.length === 0 ? 'No pages selected' : 'Selected pages are done or in progress'}
              </button>
            ) : null}
            <div className="pair">
              <button type="button" className="btn" disabled={!usable || busy !== null || chosen.length === 0} onClick={read}>Read {plural(chosen.length, 'page')}</button>
              <button type="button" className="btn" disabled={busy !== null || finished.length === 0} onClick={download}>{busy === 'zip' ? 'Compressing…' : 'Download ZIP'}</button>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
