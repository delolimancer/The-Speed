import { useCallback, useEffect, useRef, useState } from 'react';
import { ChevronLeft, ChevronRight } from 'lucide-react';
import { plural } from '../shared/plural';
import { useFocusTrap } from './useFocusTrap';

export type ReaderViewMode = 'webtoon' | 'single' | 'double';
export type WebtoonWidthPreset = 'fit' | 'md' | 'lg' | 'full';

const VIEW_MODES: { id: ReaderViewMode; label: string }[] = [{ id: 'webtoon', label: 'Scroll' }, { id: 'single', label: 'Single' }, { id: 'double', label: 'Double' }];
const WIDTHS: { id: WebtoonWidthPreset; label: string; title: string }[] = [
  { id: 'fit', label: '1:1', title: 'Actual size, sharpest' }, { id: 'md', label: 'Narrow', title: '768 px wide' },
  { id: 'lg', label: 'Medium', title: '1024 px wide' }, { id: 'full', label: 'Full', title: 'As wide as the screen' },
];
const TOAST_MS = 3500;
/** A page whose size the site did not tell is assumed this wide until it has loaded. */
const USUAL_WIDTH_PX = 768;
const SMALLEST_PAGE_PX = 500;

export interface ChapterReaderPage {
  id: string;
  url: string;
  width: number;
  height: number;
  top: number;
  isTranslated: boolean;
  translatedUrl?: string;
  jobId?: number;
  status?: 'idle' | 'queued' | 'processing' | 'completed' | 'error';
}

export interface ChapterReaderModalProps {
  isOpen: boolean;
  onClose: () => void;
  pages: ChapterReaderPage[];
  title?: string;
  onExportZip?: () => void | Promise<void>;
  onTranslateAll?: (urls: string[]) => void;
  isTranslatingChapter?: boolean;
  /** Finds an original whose address no longer opens. */
  onMissingOriginal?: (url: string) => Promise<string | null>;
  /** Page the site is showing; the reader opens there. */
  startPage?: number;
}

/**
 * All pages of the chapter over the whole window. It opens at once with the original pages; each one is replaced by
 * its translation when that arrives.
 *
 * @param props - Pages, and what the site's script does for the reader.
 * @returns The reader, or null while it is closed.
 */
export default function ChapterReaderModal({ isOpen, onClose, pages, title, onExportZip, onTranslateAll, onMissingOriginal, isTranslatingChapter = false, startPage = 1 }: ChapterReaderModalProps) {
  const [viewMode, setViewMode] = useState<ReaderViewMode>('webtoon');
  const [width, setWidth] = useState<WebtoonWidthPreset>('fit');
  /** Real widths of the pages, known once a page has loaded ('fit' shows them pixel for pixel). */
  const [pageWidths, setPageWidths] = useState<Record<string, number>>({});
  const [showOriginal, setShowOriginal] = useState(false);
  /** Copies of originals, by the address the site used; '' while one is looked for or when there is none. */
  const [found, setFound] = useState<Record<string, string>>({});
  const [isRtl, setIsRtl] = useState(true); // manga
  /** Page being read, from 0; in the two page view the first of the two. */
  const [current, setCurrent] = useState(0);
  const [exporting, setExporting] = useState(false);
  const [toast, setToast] = useState<{ text: string; bad: boolean } | null>(null);
  const viewport = useRef<HTMLDivElement>(null);
  const modal = useRef<HTMLDivElement>(null);

  useFocusTrap(modal, isOpen);

  const total = pages.length;
  const step = viewMode === 'double' ? 2 : 1;
  const done = pages.filter((p) => p.isTranslated).length;
  // From the page being read on, then the ones before it.
  const waiting = [...pages.slice(current), ...pages.slice(0, current)].filter((p) => !p.isTranslated).map((p) => p.url);
  const turn = useCallback((by: number) => setCurrent((c) => { const next = c + by; return next < 0 ? 0 : next >= total ? c : next; }), [total]);

  const goTo = (index: number) => {
    setCurrent(index);
    viewport.current?.querySelector(`[data-reader-page="${index + 1}"]`)?.scrollIntoView?.();
  };

  useEffect(() => {
    if (!toast || toast.bad) return; // an error stays until the next message
    const timer = setTimeout(() => setToast(null), TOAST_MS);
    return () => clearTimeout(timer);
  }, [toast]);

  useEffect(() => {
    if (!isOpen) return;
    const before = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    if (startPage > 1) goTo(startPage - 1);
    return () => { document.body.style.overflow = before; };
  }, [isOpen]);

  useEffect(() => {
    if (!isOpen) return;
    const onKey = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.isContentEditable)) return;
      const plain = !e.altKey && !e.ctrlKey && !e.metaKey;
      const key = e.key.toLowerCase();
      if (key === 'escape') onClose();
      else if (key === 'f' && plain) setShowOriginal((o) => !o);
      else if (key === 'w' && plain && viewMode === 'webtoon') setWidth((w) => WIDTHS[(WIDTHS.findIndex((x) => x.id === w) + 1) % WIDTHS.length].id);
      else if (viewMode !== 'webtoon' && (key === 'arrowleft' || key === 'arrowright')) turn((key === 'arrowleft') === isRtl ? step : -step);
      else return;
      e.preventDefault();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [isOpen, onClose, viewMode, isRtl, step, turn]);

  const onScroll = () => {
    const box = viewport.current;
    if (viewMode !== 'webtoon' || !box) return;
    const middle = box.scrollTop + box.clientHeight / 2;
    const at = [...box.querySelectorAll<HTMLElement>('[data-reader-page]')].find((el) => middle >= el.offsetTop && middle <= el.offsetTop + el.offsetHeight);
    if (at) setCurrent(Number(at.dataset.readerPage) - 1);
  };

  const exportZip = async () => {
    if (!onExportZip || exporting) return;
    setExporting(true);
    try { await onExportZip(); setToast({ text: `Downloading ${plural(done, 'page')}.`, bad: false }); }
    catch { setToast({ text: 'The pages could not be compressed. Try again later.', bad: true }); }
    finally { setExporting(false); }
  };

  if (!isOpen) return null;

  const picture = (page: ChapterReaderPage, index: number) => {
    const failed = page.status === 'error' && !page.isTranslated;
    const src = !showOriginal && page.isTranslated && page.translatedUrl ? page.translatedUrl : found[page.url] || page.url;
    return (
      <>
        <img
          src={src}
          alt={`Page ${index + 1}`}
          loading={viewMode !== 'webtoon' || index < 3 ? 'eager' : 'lazy'}
          className="lat-reader-page-img"
          draggable={false}
          onError={() => {
            if (src !== page.url || !onMissingOriginal || page.url in found) return;
            setFound((f) => ({ ...f, [page.url]: '' }));
            void onMissingOriginal(page.url).then((copy) => { if (copy) setFound((f) => ({ ...f, [page.url]: copy })); });
          }}
          onLoad={(e) => {
            const real = e.currentTarget.naturalWidth;
            const key = page.id || page.url;
            if (real > 0) setPageWidths((w) => (w[key] === real ? w : { ...w, [key]: real }));
          }}
        />
        {failed ? <div className="lat-reader-page-note lat-bad">Translation failed</div>
          : isTranslatingChapter && !page.isTranslated ? <div className="lat-reader-page-note">Translating</div> : null}
      </>
    );
  };
  const last = viewMode === 'double' && current + 1 < total ? `-${current + 2}` : '';
  const forward = current + step < total;
  const group = <T extends string>(label: string, value: T, options: { id: T; label: string; title?: string }[], set: (id: T) => void) => (
    <div className="lat-reader-group" role="group" aria-label={label}>
      {options.map((o) => <button key={o.id} type="button" className={o.id === value ? 'lat-reader-btn active' : 'lat-reader-btn'} aria-pressed={o.id === value} title={o.title} onClick={() => set(o.id)}>{o.label}</button>)}
    </div>
  );

  return (
    <div ref={modal} role="dialog" aria-modal="true" aria-label="Chapter reader" className="lat-reader-modal">
      <header className="lat-reader-header">
        <button type="button" className="lat-reader-btn" title="Esc" onClick={onClose}>Close</button>
        <span className="lat-reader-title" title={title}>{title || document.title}</span>
        <span className="lat-reader-page-counter">Page {total ? current + 1 : 0}{last} / {total}</span>
        {group('View', viewMode, VIEW_MODES, (mode) => { setViewMode(mode); if (mode === 'webtoon') requestAnimationFrame(() => goTo(current)); })}
        {viewMode === 'webtoon'
          ? group('Width', width, WIDTHS, setWidth)
          : group('Reading direction', isRtl ? 'rtl' : 'ltr', [{ id: 'rtl', label: 'Right to left' }, { id: 'ltr', label: 'Left to right' }], (d) => setIsRtl(d === 'rtl'))}
        {group('Version', showOriginal ? 'original' : 'translated', [{ id: 'translated', label: 'Translation', title: 'F key' }, { id: 'original', label: 'Original', title: 'F key' }], (v) => setShowOriginal(v === 'original'))}
        {onExportZip ? <button type="button" className="lat-reader-btn" data-lat-reader-zip="true" disabled={exporting || done === 0} title={done === 0 ? 'Nothing translated yet' : `Download ${plural(done, 'translated page')}`} onClick={() => void exportZip()}>{exporting ? 'Compressing…' : 'Save ZIP'}</button> : null}
        {total > 0 && done === total ? <span className="lat-reader-status" role="status">All translated</span>
          : isTranslatingChapter ? <span className="lat-reader-status" role="status">Translating {done}/{total}</span>
            : onTranslateAll && waiting.length > 0 ? <button type="button" data-lat-translate-all="true" className="lat-reader-btn lat-reader-btn-primary" onClick={() => onTranslateAll(waiting)}>Translate {plural(waiting.length, 'page')}</button> : null}
      </header>
      <nav className="lat-reader-ruler" aria-label="Pages">
        {pages.map((p, i) => <button key={p.id || `${p.url}-${i}`} type="button" tabIndex={i === current ? 0 : -1} data-done={p.isTranslated} aria-current={i === current ? 'page' : undefined} aria-label={`Page ${i + 1}`} title={`Page ${i + 1}${p.isTranslated ? ', translated' : ''}`} onClick={() => goTo(i)} />)}
      </nav>
      {toast ? <div className={toast.bad ? 'lat-reader-toast lat-bad' : 'lat-reader-toast'} role={toast.bad ? 'alert' : 'status'}>{toast.text}</div> : null}

      <div ref={viewport} className="lat-reader-viewport" onScroll={onScroll}>
        {total === 0 ? <p className="lat-reader-empty">No comic pages found here.</p>
          : viewMode === 'webtoon' ? (
            <div className={`lat-reader-webtoon-container width-${width}`}>
              {pages.map((page, i) => (
                <div key={page.id || `${page.url}-${i}`} data-reader-page={i + 1} className="lat-reader-page-item"
                  style={{
                    aspectRatio: page.width > 0 && page.height > 0 ? `${page.width} / ${page.height}` : undefined,
                    '--lat-page-width': `${pageWidths[page.id || page.url] ?? (page.width >= SMALLEST_PAGE_PX ? page.width : USUAL_WIDTH_PX)}px`,
                  } as React.CSSProperties}>
                  {picture(page, i)}
                </div>
              ))}
            </div>
          ) : (
            <>
              <div className={isRtl ? 'lat-reader-spread rtl' : 'lat-reader-spread'}>
                {pages.slice(current, current + step).map((page, k) => <div key={page.id || page.url} className="lat-reader-leaf">{picture(page, current + k)}</div>)}
              </div>
              <button type="button" className="lat-reader-nav-prev" aria-label={isRtl ? 'Next page' : 'Previous page'} disabled={isRtl ? !forward : current === 0} onClick={() => turn(isRtl ? step : -step)}><ChevronLeft size={28} aria-hidden /></button>
              <button type="button" className="lat-reader-nav-next" aria-label={isRtl ? 'Previous page' : 'Next page'} disabled={isRtl ? current === 0 : !forward} onClick={() => turn(isRtl ? -step : step)}><ChevronRight size={28} aria-hidden /></button>
            </>
          )}
      </div>
    </div>
  );
}
