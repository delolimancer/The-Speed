import { useCallback, useEffect, useRef, useState } from 'react';
import { Trash2 } from 'lucide-react';
import type { PopupState } from '../../shared/types';
import { COMIC_FONT_PRESET_ID, CUSTOM_FONT_PREFIX, RENDER_FONT_PRESETS } from '../../shared/renderFontPresets';
import { FONT_CATALOG, type FontCatalogEntry } from '../../shared/fontCatalog';
import { deleteFont, downloadCatalogFont, importFontFile, listLibrary, type InstalledFont } from '../../shared/fontLibrary';
import { Row, Screen, Segments, Switch } from '../ui';

const PRESET_NAMES: Record<string, string> = { standard: 'System default', serif: 'Serif', monospace: 'Monospace' };
/** Vietnamese needs marks that many fonts lack, so its sample shows them. */
const sampleFor = (language: string) => (language === 'vi' ? 'Đợi tớ với, sắp muộn rồi!' : "Wait for me, we're late!");
const ALIGNMENTS = [{ id: 'auto', label: 'Auto' }, { id: 'left', label: 'Left' }, { id: 'center', label: 'Center' }, { id: 'right', label: 'Right' }] as const;
const MIN_SIZES = [4, 6, 8, 10, 12, 14, 16, 18, 20];

/** @param id - Stored choice. @returns The name of the face, for the settings list. */
export function fontName(id: string): string {
  if (id.startsWith(CUSTOM_FONT_PREFIX)) return id.slice(CUSTOM_FONT_PREFIX.length);
  return PRESET_NAMES[id] ?? RENDER_FONT_PRESETS.find((p) => p.id === id)?.label ?? id;
}

/** The lettering of the translation: the face, and how it is set. */
export default function FontScreen({ state, update, onBack }: { state: PopupState; update: (p: Partial<PopupState>) => void; onBack: () => void }) {
  const [installed, setInstalled] = useState<InstalledFont[]>([]);
  const [loading, setLoading] = useState<ReadonlySet<string>>(new Set());
  const [error, setError] = useState('');
  const file = useRef<HTMLInputElement>(null);
  const active = state.renderFontPresetId;
  const refresh = useCallback(() => listLibrary().then((l) => setInstalled(l.installed)).catch((e) => console.warn('[Popup] Fonts could not be listed:', e)), []);
  useEffect(() => { void refresh(); }, [refresh]);

  const pick = (renderFontPresetId: string) => update({ renderFontPresetId });
  const attempt = async (work: () => Promise<InstalledFont>, failure: string) => {
    setError('');
    try { const font = await work(); await refresh(); pick(CUSTOM_FONT_PREFIX + font.family); } catch (e) { setError(`${failure}: ${e instanceof Error ? e.message : String(e)}`); }
  };
  const download = async (entry: FontCatalogEntry) => {
    setLoading((l) => new Set(l).add(entry.id));
    await attempt(() => downloadCatalogFont(entry), `Could not download ${entry.label}`);
    setLoading((l) => new Set([...l].filter((id) => id !== entry.id)));
  };
  const remove = async (font: InstalledFont) => {
    await deleteFont(font.id);
    if (active === CUSTOM_FONT_PREFIX + font.family) pick(COMIC_FONT_PRESET_ID);
    await refresh();
  };

  const own = new Set(installed.map((f) => f.family));
  const option = (id: string, name: string, family: string, end?: React.ReactNode) => (
    <li key={id}><div className="choice">
      <button type="button" role="radio" className="pick" aria-checked={active === id} onClick={() => pick(id)}>
        <span className="dot" aria-hidden />
        <span className="grow"><span className="cut" style={{ display: 'block', fontFamily: family, fontSize: 17 }}>{sampleFor(state.targetLang)}</span><span className="quiet">{name}</span></span>
      </button>{end}</div></li>
  );
  return (
    <Screen title="Font" onBack={onBack}>
      <ul className="choices" role="radiogroup" aria-label="Fonts">
        {RENDER_FONT_PRESETS.map((p) => option(p.id, fontName(p.id), p.fontFamily))}
        {installed.map((f) => option(CUSTOM_FONT_PREFIX + f.family, f.label, `"${f.family}", sans-serif`,
          <button type="button" className="icon" aria-label={`Remove ${f.label}`} onClick={() => void remove(f)}><Trash2 size={16} aria-hidden /></button>))}
      </ul>
      <div className="foot" style={{ display: 'grid', gap: 8 }}>
        {error ? <p className="bad" role="alert">{error}</p> : null}
        <button type="button" className="btn" onClick={() => file.current?.click()}>Use a font from this computer</button>
        <input ref={file} type="file" hidden accept=".ttf,.otf,.woff,.woff2" aria-label="Font file" onChange={(e) => { const f = e.target.files?.[0]; e.target.value = ''; if (f) void attempt(() => importFontFile(f), 'This file is not a usable font'); }} />
      </div>
      <div className="group" style={{ borderTop: '1px solid var(--line)' }}>
        <h2>Style</h2>
        <Row title="Bold"><Switch checked={state.renderFontBold} label="Bold" onChange={(renderFontBold) => update({ renderFontBold })} /></Row>
        <Row title="Italic"><Switch checked={state.renderFontItalic ?? false} label="Italic" onChange={(renderFontItalic) => update({ renderFontItalic })} /></Row>
        <Row title="Outline" note="Keeps text readable on top of artwork"><Switch checked={!state.renderFontStrokeDisabled} label="Outline" onChange={(on) => update({ renderFontStrokeDisabled: !on })} /></Row>
        <div className="pad" style={{ paddingTop: 6 }}>
          <div className="field"><span>Alignment</span><Segments wide label="Alignment" value={state.renderFontAlignment ?? 'auto'} options={ALIGNMENTS} onChange={(renderFontAlignment) => update({ renderFontAlignment })} /></div>
          <label className="field"><span>Smallest size</span>
            <select value={state.renderFontMinSize ?? 6} onChange={(e) => update({ renderFontMinSize: Number(e.target.value) })}>
              {[...new Set([...MIN_SIZES, state.renderFontMinSize ?? 6])].sort((a, b) => a - b).map((n) => <option key={n} value={n}>{n} px</option>)}
            </select></label>
        </div>
      </div>
      <div className="group">
        <h2>More fonts</h2>
        <ul className="choices">
          {FONT_CATALOG.filter((f) => !own.has(f.family)).map((f) => (
            <li key={f.id} className="row"><span className="grow">{f.label}<span className="quiet" style={{ display: 'block' }}>{Math.max(1, Math.round(f.sizeBytes / 1024))} KB</span></span>
              <button type="button" className="btn small" aria-label={`Download ${f.label}`} disabled={loading.has(f.id)} onClick={() => void download(f)}>{loading.has(f.id) ? 'Downloading' : 'Download'}</button></li>
          ))}
        </ul>
      </div>
    </Screen>
  );
}
