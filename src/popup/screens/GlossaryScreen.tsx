import { useState } from 'react';
import { Trash2 } from 'lucide-react';
import type { PopupState } from '../../shared/types';
import { MAX_GLOSSARY_ENTRIES, MAX_GLOSSARY_TERM_LENGTH, normalizeGlossaryEntries } from '../../shared/glossary';
import { Screen, Switch } from '../ui';

/** Names and terms that should always be translated the same way. */
export default function GlossaryScreen({ state, update, onBack }: { state: PopupState; update: (p: Partial<PopupState>) => void; onBack: () => void }) {
  const [from, setFrom] = useState('');
  const [to, setTo] = useState('');
  const entries = normalizeGlossaryEntries(state.glossaryEntries);
  const full = entries.length >= MAX_GLOSSARY_ENTRIES;
  const source = from.trim();
  const target = to.trim();
  const known = entries.some((e) => e.source === source);
  const add = () => {
    if (full || known || !source || !target) return;
    update({ glossaryEntries: [...entries, { source, target }], glossaryEnabled: true });
    setFrom(''); setTo('');
  };
  return (
    <Screen title="Glossary" onBack={onBack}>
      <div className="pad">
        <div className="line"><span className="grow">Use the glossary<span className="quiet" style={{ display: 'block' }}>Works with AI services and models on this computer, not with Google Translate or DeepL.</span></span>
          <Switch checked={state.glossaryEnabled} label="Use the glossary" onChange={(glossaryEnabled) => update({ glossaryEnabled })} /></div>
        <form style={{ display: 'grid', gap: 10 }} onSubmit={(e) => { e.preventDefault(); add(); }}>
          <div className="pair">
            <label className="field"><span>Original</span><input type="text" value={from} maxLength={MAX_GLOSSARY_TERM_LENGTH} placeholder="先輩" onChange={(e) => setFrom(e.target.value)} /></label>
            <label className="field"><span>Translation</span><input type="text" value={to} maxLength={MAX_GLOSSARY_TERM_LENGTH} placeholder="Senpai" onChange={(e) => setTo(e.target.value)} /></label>
          </div>
          {known && source ? <p className="quiet">This term is already in the glossary.</p> : null}
          <button type="submit" className="btn" disabled={full || known || !source || !target}>{full ? `Full (${MAX_GLOSSARY_ENTRIES} terms)` : 'Add to glossary'}</button>
        </form>
        <div className="entries">
          {entries.map((e, i) => (
            <div className="entry" key={e.source}><span className="grow cut" title={e.source}>{e.source}</span><span className="grow cut" title={e.target}>{e.target}</span>
              <button type="button" className="icon" aria-label={`Remove ${e.source}`} onClick={() => update({ glossaryEntries: entries.filter((_, k) => k !== i) })}><Trash2 size={16} aria-hidden /></button></div>
          ))}
        </div>
      </div>
    </Screen>
  );
}
