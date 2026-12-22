import { useEffect, useState } from 'react';
import { X } from 'lucide-react';
import { plural } from '../shared/plural';

const SCROLL_END_MS = 400;

/**
 * The button in the corner of a site that shows a chapter. It fades while the page scrolls under it.
 *
 * @param props - How many pages were found, and what its two buttons do.
 * @returns The button, or null when there is no chapter to read.
 */
export default function ChapterReaderFloatingPill({ pageCount, onOpen, onDismiss }: { pageCount: number; onOpen: () => void; onDismiss: () => void }) {
  const [scrolling, setScrolling] = useState(false);
  useEffect(() => {
    let timer: ReturnType<typeof setTimeout> | undefined;
    const onScroll = () => { setScrolling(true); clearTimeout(timer); timer = setTimeout(() => setScrolling(false), SCROLL_END_MS); };
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => { window.removeEventListener('scroll', onScroll); clearTimeout(timer); };
  }, []);
  if (pageCount < 2) return null;
  return (
    <div className={scrolling ? 'lat-reader-pill lat-scrolling' : 'lat-reader-pill'}>
      <button type="button" className="lat-reader-pill-btn" onClick={onOpen}>Read the whole chapter <span className="lat-reader-pill-count">{plural(pageCount, 'page')}</span></button>
      <button type="button" className="lat-reader-pill-close" title="Hide on this page" aria-label="Hide on this page" onClick={(e) => { e.stopPropagation(); onDismiss(); }}><X size={14} aria-hidden /></button>
    </div>
  );
}
