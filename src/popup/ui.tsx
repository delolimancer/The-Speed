import { useEffect, useLayoutEffect, useRef, type ReactNode } from 'react';
import { ChevronLeft, ChevronRight } from 'lucide-react';

/** @param props - Current value, what it controls (read aloud) and the change handler. @returns An on/off switch. */
export function Switch({ checked, label, onChange, disabled }: { checked: boolean; label: string; onChange: (next: boolean) => void; disabled?: boolean }) {
  return <button type="button" role="switch" className="switch" aria-checked={checked} aria-label={label} disabled={disabled} onClick={() => onChange(!checked)} />;
}

/** @param props - Options and the chosen one. @returns A row of buttons of which one is pressed. */
export function Segments<T extends string>({ value, options, label, onChange, wide }: { value: T; options: readonly { id: T; label: string }[]; label: string; onChange: (next: T) => void; wide?: boolean }) {
  return (
    <div role="group" aria-label={label} className={wide ? 'segments wide' : 'segments'}>
      {options.map((o) => <button key={o.id} type="button" aria-pressed={o.id === value} onClick={() => onChange(o.id)}>{o.label}</button>)}
    </div>
  );
}

/** @param props - Title, optional note and the control at the end. @returns A line of the settings list. */
export function Row({ title, note, children }: { title: string; note?: ReactNode; children: ReactNode }) {
  return (
    <div className="row">
      <span className="grow">{title}{note ? <span className="quiet" style={{ display: 'block' }}>{note}</span> : null}</span>
      {children}
    </div>
  );
}

/** @param props - Title, the current value and what opens. @returns A line of the settings list that opens a screen. */
export function OpenRow({ title, value, onOpen }: { title: string; value?: string; onOpen: () => void }) {
  return (
    <button type="button" className="row" onClick={onOpen}>
      <span className="grow">{title}</span>
      {value ? <span className="value cut">{value}</span> : null}
      <ChevronRight size={16} className="go" aria-hidden />
    </button>
  );
}

/** @param props - Title, content and the way back (also Escape). @returns A screen opened from the settings list. */
export function Screen({ title, onBack, children }: { title: string; onBack: () => void; children: ReactNode }) {
  const back = useRef<HTMLButtonElement>(null);
  const leave = useRef(onBack);
  leave.current = onBack;
  useLayoutEffect(() => { const page = back.current?.closest('main'); if (page) page.scrollTop = 0; }, []);
  useEffect(() => {
    back.current?.focus({ preventScroll: true });
    const key = (e: KeyboardEvent) => { if (e.key === 'Escape') { e.preventDefault(); leave.current(); } };
    window.addEventListener('keydown', key);
    return () => window.removeEventListener('keydown', key);
  }, []);
  return (
    <section aria-label={title}>
      <div className="screen-head">
        <button ref={back} type="button" className="icon" aria-label="Back to Settings" onClick={onBack}><ChevronLeft size={20} aria-hidden /></button>
        <h2>{title}</h2>
      </div>
      {children}
    </section>
  );
}
