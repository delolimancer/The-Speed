import { useState } from 'react';
import { Trash2 } from 'lucide-react';
import type { PopupState } from '../../shared/types';
import { isValidCssSelector, normalizeDomain } from '../../shared/siteRules';
import { APP_NAME } from '../../shared/brand';
import { Screen } from '../ui';

/** The shared rule only looks at the characters; the browser itself says whether the selector can be used. */
function works(selector: string): boolean {
  if (!isValidCssSelector(selector)) return false;
  try { document.createDocumentFragment().querySelector(selector); return true; } catch { return false; }
}

/** Sites the extension leaves alone, and sites where the user says which pictures are the pages. */
export default function SitesScreen({ state, update, onBack }: { state: PopupState; update: (p: Partial<PopupState>) => void; onBack: () => void }) {
  const [off, setOff] = useState('');
  const [site, setSite] = useState('');
  const [selector, setSelector] = useState('');
  const { disabledDomains, siteRules } = state;
  const badSelector = selector.trim() !== '' && !works(selector.trim());

  const addOff = () => { const d = normalizeDomain(off); if (d && !disabledDomains.includes(d)) update({ disabledDomains: [...disabledDomains, d] }); setOff(''); };
  const addRule = () => {
    const domain = normalizeDomain(site); const rule = { domain, selector: selector.trim(), enabled: true };
    if (!domain || !works(rule.selector)) return;
    update({ siteRules: siteRules.some((r) => r.domain === domain) ? siteRules.map((r) => (r.domain === domain ? rule : r)) : [...siteRules, rule] });
    setSite(''); setSelector('');
  };
  return (
    <Screen title="Sites" onBack={onBack}>
      <div className="pad">
        <h3><b>Turned off on</b></h3>
        <form className="line" onSubmit={(e) => { e.preventDefault(); addOff(); }}>
          <input type="text" className="grow" aria-label="Site to turn off" value={off} placeholder="example.com" onChange={(e) => setOff(e.target.value)} />
          <button type="submit" className="btn small" disabled={!off.trim()}>Add</button>
        </form>
        {disabledDomains.length === 0 ? <p className="quiet">{APP_NAME} runs on every site.</p> : (
          <div className="entries">{disabledDomains.map((d) => (
            <div className="entry" key={d}><span className="grow cut">{d}</span><button type="button" className="icon" aria-label={`Turn back on for ${d}`} onClick={() => update({ disabledDomains: disabledDomains.filter((x) => x !== d) })}><Trash2 size={16} aria-hidden /></button></div>
          ))}</div>
        )}
        <h3><b>Choose the pictures yourself</b></h3>
        <p className="quiet">For sites where {APP_NAME} picks the wrong pictures or misses some. You need the CSS selector of the comic pages.</p>
        <form style={{ display: 'grid', gap: 10 }} onSubmit={(e) => { e.preventDefault(); addRule(); }}>
          <label className="field"><span>Site</span><input type="text" value={site} placeholder="example.com" onChange={(e) => setSite(e.target.value)} /></label>
          <label className="field"><span>CSS selector</span><input type="text" value={selector} placeholder="#readerarea img" onChange={(e) => setSelector(e.target.value)} /></label>
          {badSelector ? <p className="bad" role="alert">This selector is not valid.</p> : null}
          <button type="submit" className="btn" disabled={!site.trim() || !selector.trim() || badSelector}>Save</button>
        </form>
        <div className="entries">{siteRules.map((r, i) => (
          <div className="entry" key={r.domain}>
            <input type="checkbox" checked={r.enabled} aria-label={`Use the rule for ${r.domain}`} onChange={() => update({ siteRules: siteRules.map((x, k) => (k === i ? { ...x, enabled: !x.enabled } : x)) })} />
            <span className="grow cut">{r.domain}<span className="quiet mono cut" style={{ display: 'block' }}>{r.selector}</span></span>
            <button type="button" className="icon" aria-label={`Remove the rule for ${r.domain}`} onClick={() => update({ siteRules: siteRules.filter((_, k) => k !== i) })}><Trash2 size={16} aria-hidden /></button>
          </div>
        ))}</div>
      </div>
    </Screen>
  );
}
