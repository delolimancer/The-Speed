import { useLayoutEffect, useRef, useState } from 'react';
import type { HistoryRetentionPeriod, ModelCategory, PopupState } from '../shared/types';
import { APP_NAME } from '../shared/brand';
import { plural } from '../shared/plural';
import { DEFAULT_SFX_POLICY } from '../shared/sfx/sfxPolicy';
import { DEFAULT_BUBBLE_MODE } from '../shared/bubbleTiers';
import { ModelList } from './ModelList';
import { OpenRow, Row, Screen, Segments } from './ui';
import { SFX_LABELS } from './labels';
import { useModels, type ModelItem } from './useModels';
import TranslatorScreen from './screens/TranslatorScreen';
import FallbackScreen from './screens/FallbackScreen';
import GlossaryScreen from './screens/GlossaryScreen';
import PromptScreen from './screens/PromptScreen';
import SitesScreen from './screens/SitesScreen';
import KeysScreen from './screens/KeysScreen';
import FontScreen, { fontName } from './screens/FontScreen';
import GpuScreen from './screens/GpuScreen';

type Update = (patch: Partial<PopupState>) => void;
type ScreenId = 'translator' | 'fallback' | 'glossary' | 'prompt' | 'ocr' | 'bubble' | 'inpaint' | 'color' | 'font' | 'sites' | 'keys' | 'gpu';
const KEEP: { id: HistoryRetentionPeriod; label: string }[] = [{ id: '1day', label: '1 day' }, { id: '1week', label: '1 week' }, { id: '1month', label: '1 month' }, { id: 'never', label: 'Forever' }];
const nameOf = (items: ModelItem[], id: string) => items.find((i) => i.id === id && i.isDownloaded)?.name ?? items.find((i) => i.isDownloaded)?.name;

/** Everything that is set once: what each step uses, how pages are read, what the machine may spend. */
export default function SettingsTab({ state, update, probe }: { state: PopupState; update: Update; probe: () => Promise<boolean> }) {
  const [open, show] = useState<ScreenId | null>(null);
  const left = useRef(0);
  const list = useRef<HTMLDivElement>(null);
  const setOpen = (id: ScreenId | null) => { if (id) left.current = list.current?.closest('main')?.scrollTop ?? 0; show(id); };
  useLayoutEffect(() => { const page = list.current?.closest('main'); if (!open && page) page.scrollTop = left.current; }, [open]);
  const models = useModels(state, update);
  const { lists } = models;
  const onBack = () => setOpen(null);
  const shared = { state, update, onBack };

  const steps: Record<'ocr' | 'bubble' | 'inpaint' | 'color', { title: string; note: string; items: ModelItem[]; active: string; category: ModelCategory; pick: (id: string) => void }> = {
    ocr: { title: 'Text recognition', note: 'Reads the original text in the picture.', items: lists.ocr, active: state.activeOcrId, category: 'ocr', pick: (activeOcrId) => update({ activeOcrId }) },
    bubble: { title: 'Speech bubbles', note: 'Finds the space inside each bubble so the translation fits.', items: lists.bubble, active: state.bubbleMode ?? DEFAULT_BUBBLE_MODE, category: 'bubble', pick: (id) => update({ bubbleMode: id as PopupState['bubbleMode'] }) },
    inpaint: { title: 'Text removal', note: 'Redraws the artwork behind the original text.', items: lists.inpaint, active: state.activeInpaintId, category: 'inpaint', pick: (activeInpaintId) => update({ activeInpaintId }) },
    color: { title: 'Coloring', note: 'Colors black-and-white comics. Pages take longer.', items: lists.color, active: state.activeColorId ?? 'none', category: 'color', pick: (activeColorId) => update({ activeColorId }) },
  };

  if (open === 'translator') return <TranslatorScreen {...shared} models={models} />;
  if (open === 'fallback') return <FallbackScreen {...shared} models={models} />;
  if (open === 'glossary') return <GlossaryScreen {...shared} />;
  if (open === 'prompt') return <PromptScreen {...shared} />;
  if (open === 'font') return <FontScreen {...shared} />;
  if (open === 'sites') return <SitesScreen {...shared} />;
  if (open === 'keys') return <KeysScreen onBack={onBack} />;
  if (open === 'gpu') return <GpuScreen {...shared} probe={probe} />;
  if (open) {
    const step = steps[open];
    return (
      <Screen title={step.title} onBack={onBack}>
        <div className="pad" style={{ paddingBottom: 8 }}><p className="quiet">{step.note}</p>{models.notice ? <p role="status">{models.notice}</p> : null}</div>
        <ModelList label={step.title} items={step.items} active={step.active} category={step.category} models={models} onPick={step.pick} />
      </Screen>
    );
  }

  const step = (id: keyof typeof steps) => <OpenRow title={steps[id].title} value={nameOf(steps[id].items.filter((i) => i.id === steps[id].active).concat(steps[id].items), steps[id].active)} onOpen={() => setOpen(id)} />;
  const count = (n: number, unit: string) => (n > 0 ? plural(n, unit) : 'None');
  return (
    <>
      <div className="group" ref={list}>
        <h2>Translation</h2>
        <OpenRow title="Translator" value={nameOf([...lists.services, ...lists.local].filter((i) => i.id === state.activeEngineId), state.activeEngineId)} onOpen={() => setOpen('translator')} />
        <OpenRow title="If the translator fails" value={count(state.fallbackChain.length, 'backup')} onOpen={() => setOpen('fallback')} />
        <OpenRow title="Glossary" value={state.glossaryEnabled ? count(state.glossaryEntries.length, 'term') : 'Off'} onOpen={() => setOpen('glossary')} />
        <OpenRow title="Instructions for AI" value={state.customPrompt?.trim() || 'None'} onOpen={() => setOpen('prompt')} />
      </div>
      <div className="group">
        <h2>Pages</h2>
        {step('ocr')}
        {step('bubble')}
        {step('inpaint')}
        <OpenRow title="Font" value={fontName(state.renderFontPresetId)} onOpen={() => setOpen('font')} />
        <Row title="Sound effects">
          <Segments label="Sound effects" value={state.sfxPolicy ?? DEFAULT_SFX_POLICY} options={(Object.keys(SFX_LABELS) as (keyof typeof SFX_LABELS)[]).map((id) => ({ id, label: SFX_LABELS[id] }))} onChange={(sfxPolicy) => update({ sfxPolicy })} />
        </Row>
        {step('color')}
      </div>
      <div className="group">
        <h2>Reading</h2>
        <Row title="Translate button on pictures">
          <Segments label="Translate button on pictures" value={state.manualMode} options={[{ id: 'hover', label: 'On hover' }, { id: 'persistent', label: 'Always' }]} onChange={(manualMode) => update({ manualMode })} />
        </Row>
        <OpenRow title="Sites" value={state.disabledDomains.length > 0 ? `Off on ${plural(state.disabledDomains.length, 'site')}` : 'On everywhere'} onOpen={() => setOpen('sites')} />
        <OpenRow title="Keyboard shortcuts" onOpen={() => setOpen('keys')} />
        <label className="row"><span className="grow">Keep translations for</span>
          <select value={state.historyRetention} onChange={(e) => update({ historyRetention: e.target.value as HistoryRetentionPeriod })}>{KEEP.map((k) => <option key={k.id} value={k.id}>{k.label}</option>)}</select></label>
      </div>
      <div className="group">
        <h2>This computer</h2>
        <OpenRow title="Graphics card" value={state.webgpuSupported !== true ? 'Not available' : state.webgpuMaster ? 'On' : 'Off'} onOpen={() => setOpen('gpu')} />
        <label className="row"><span className="grow">Pages at a time</span>
          <select value={Math.min(5, Math.max(1, state.concurrency))} onChange={(e) => update({ concurrency: Number(e.target.value) })}>{[1, 2, 3, 4, 5].map((n) => <option key={n} value={n}>{n}</option>)}</select></label>
        <Row title="Appearance">
          <Segments label="Appearance" value={state.isDark ? 'dark' : 'light'} options={[{ id: 'light', label: 'Light' }, { id: 'dark', label: 'Dark' }]} onChange={(v) => update({ isDark: v === 'dark' })} />
        </Row>
      </div>
      <p className="foot quiet">{APP_NAME} {chrome.runtime.getManifest?.().version}</p>
    </>
  );
}
