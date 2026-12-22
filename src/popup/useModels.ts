import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import modelsRegistryData from '../shared/models-registry.json';
import type { ModelCategory, PopupState } from '../shared/types';
import { INPAINT_TIER_CATALOG } from '../shared/inpaintTiers';
import { COLOR_TIER_CATALOG } from '../shared/colorTiers';
import { DEFAULT_OCR_TIER_ID, OCR_TIER_CATALOG } from '../shared/ocrTiers';
import { defaultGroupFor, orderEngines, RECOMMENDED_TRANSLATION_MODELS } from '../shared/engineOrdering';
import { isLlmGpuAvailable } from '../shared/utils/hardwareUtils';
import { formatVramEstimate } from '../shared/utils/formatVramEstimate';
import { apiName, BUBBLE_LABELS, MODEL_LABELS } from './labels';

/** One line of a list of engines. */
export interface ModelItem {
  id: string;
  name: string;
  note?: string;
  /** Ready to be chosen: built in, or its files are here. */
  isDownloaded: boolean;
  /** What a download fetches, when that is another id than the choice itself. */
  file?: string;
  /** Files that can be fetched again and may therefore be removed. */
  removable?: boolean;
  /** Chosen only while the graphics card may be used for translation. */
  blocked?: string;
}
export interface Download { progress: number; status: string }
type Listed = Exclude<ModelCategory, 'bubble'>;

const BUBBLE_FILE = 'bubble-yolo';
const LOCAL_TRANSLATORS = modelsRegistryData.filter((m) => m.engine === 'webllm');
const ask = (type: string, payload?: object) => chrome.runtime.sendMessage({ type, target: 'background', source: 'popup', request: true, ...(payload ? { payload } : {}) });
const DEFAULTS: Record<Listed, string> = { translation: 'gg-translate', inpaint: 'simple', color: 'none', ocr: DEFAULT_OCR_TIER_ID };

/**
 * What can be chosen for every step, what is downloaded, and the downloads under way.
 *
 * A selection whose files are missing is put back to the step's default: the pipeline would otherwise
 * download gigabytes the user never asked for, or fail on every page.
 *
 * @param state - Current settings.
 * @param update - Changes settings.
 * @returns The lists, the downloads and the commands on them.
 */
export function useModels(state: PopupState, update: (patch: Partial<PopupState>) => void) {
  const [ready, setReady] = useState<ReadonlySet<string>>(new Set());
  const [downloads, setDownloads] = useState<Record<string, Download>>({});
  const [notice, setNotice] = useState<string | null>(null);
  const now = useRef({ state, update });
  now.current = { state, update };
  const asked = useRef(new Set<string>());

  const forget = useCallback((ids: readonly string[], category: ModelCategory) => {
    const gone = new Set(ids);
    setReady((r) => new Set([...r].filter((id) => !gone.has(id))));
    setDownloads((d) => Object.fromEntries(Object.entries(d).filter(([id]) => !gone.has(id))));
    const s = now.current.state;
    const patch: Partial<PopupState> = {};
    if (category === 'translation' && gone.has(s.activeEngineId)) {
      patch.activeEngineId = DEFAULTS.translation;
      patch.fallbackChain = (s.fallbackChain ?? []).filter((id) => !gone.has(id));
    }
    if (category === 'ocr' && gone.has(s.activeOcrId)) patch.activeOcrId = DEFAULTS.ocr;
    if (category === 'color' && gone.has(s.activeColorId ?? '')) patch.activeColorId = DEFAULTS.color;
    if (Object.keys(patch).length > 0) now.current.update(patch);
  }, []);

  useEffect(() => {
    const onMessage = (message: { type?: string; payload?: any }) => {
      const p = message.payload;
      if (message.type === 'MODEL_DOWNLOAD_PROGRESS') {
        setDownloads((d) => ({ ...d, [p.modelId]: { progress: p.progress, status: p.status } }));
        if (p.progress >= 1 || p.status === 'ready') setReady((r) => new Set(r).add(p.modelId));
      }
      if (message.type === 'MODEL_DOWNLOAD_ERROR') setDownloads((d) => ({ ...d, [p.modelId]: { progress: 0, status: `Failed: ${p.error}` } }));
      if (message.type === 'MODEL_DELETED' && p?.modelId) forget([p.modelId, ...(p.alsoRemoved ?? [])], p.category ?? 'translation');
    };
    chrome.runtime.onMessage.addListener(onMessage);
    void ask('GET_ACTIVE_DOWNLOADS').then((r) => { if (r?.downloads) setDownloads((d) => ({ ...r.downloads, ...d })); }).catch(() => {});

    const modelIds = [...LOCAL_TRANSLATORS, ...INPAINT_TIER_CATALOG, ...COLOR_TIER_CATALOG, ...OCR_TIER_CATALOG].map((m) => m.id).concat(BUBBLE_FILE);
    void ask('GET_MODEL_STATUSES', { modelIds }).then((r) => {
      if (r?.status !== 'success') throw new Error(r?.error ?? 'no answer');
      const has = (id: string) => Boolean(r.statuses[id]);
      setReady((old) => new Set([...old, ...modelIds.filter(has)]));
      setDownloads((d) => ({ ...r.downloads, ...d }));
      const s = now.current.state;
      const missing = (id: string | undefined, catalog: readonly { id: string; isBuiltin?: boolean }[]) => catalog.some((m) => m.id === id && !m.isBuiltin && !has(m.id));
      const patch: Partial<PopupState> = {};
      if (missing(s.activeEngineId, LOCAL_TRANSLATORS)) patch.activeEngineId = DEFAULTS.translation;
      if (missing(s.activeInpaintId, INPAINT_TIER_CATALOG)) patch.activeInpaintId = DEFAULTS.inpaint;
      if (missing(s.activeColorId, COLOR_TIER_CATALOG)) patch.activeColorId = DEFAULTS.color;
      if (s.activeOcrId !== DEFAULTS.ocr && missing(s.activeOcrId, OCR_TIER_CATALOG)) patch.activeOcrId = DEFAULTS.ocr;
      if (Object.keys(patch).length > 0) now.current.update(patch);
    }).catch((error) => console.warn('[Popup] Model status unavailable:', error));
    return () => chrome.runtime.onMessage.removeListener(onMessage);
  }, [forget]);

  const download = useCallback(async (item: ModelItem, category: ModelCategory) => {
    const id = item.file ?? item.id;
    if (asked.current.has(id)) return;
    asked.current.add(id);
    setDownloads((d) => ({ ...d, [id]: { progress: 0, status: 'Queued' } }));
    try {
      const r = await ask('START_MODEL_DOWNLOAD', { modelId: id, category });
      if (r?.status !== 'success') throw new Error(r?.error || 'no answer');
    } catch (error) {
      setDownloads((d) => ({ ...d, [id]: { progress: 0, status: `Failed: ${error instanceof Error ? error.message : String(error)}` } }));
    } finally {
      asked.current.delete(id);
    }
  }, []);

  const remove = useCallback(async (item: ModelItem, category: ModelCategory) => {
    setNotice(null);
    try {
      const r = await ask('DELETE_MODEL', { modelId: item.id, category });
      if (r?.status !== 'success') throw new Error(r?.error || 'no answer');
      const also: string[] = r.alsoRemoved ?? [];
      forget([item.id, ...also], category);
      setNotice(also.length > 0 ? `Removed ${item.name}. ${also.join(', ')} used the same files and must be downloaded again too.` : `Removed ${item.name}.`);
    } catch (error) {
      setNotice(`Could not remove ${item.name}: ${error instanceof Error ? error.message : String(error)}`);
    }
  }, [forget]);

  const lists = useMemo(() => {
    const tier = (t: { id: string; name: string; isBuiltin?: boolean; sizeEstimate?: string }): ModelItem => ({
      id: t.id, name: MODEL_LABELS[t.id]?.name ?? t.name,
      note: MODEL_LABELS[t.id]?.note ?? (t.sizeEstimate && t.sizeEstimate !== 'bundled' ? t.sizeEstimate : undefined),
      isDownloaded: Boolean(t.isBuiltin || ready.has(t.id)),
    });
    const sorted = (items: ModelItem[], id: string) => orderEngines(items, defaultGroupFor(id));
    const gpu = isLlmGpuAvailable(state);
    const local = state.webgpuSupported === false ? [] : LOCAL_TRANSLATORS.map((m): ModelItem => ({
      id: m.id, name: m.name, note: formatVramEstimate(m.vramEstimate) || undefined, isDownloaded: ready.has(m.id), removable: true,
      blocked: gpu ? undefined : 'Turn on the graphics card for translation first',
    }));
    return {
      services: [
        { id: 'gg-translate', ...MODEL_LABELS['gg-translate'], isDownloaded: true },
        ...(state.customApis ?? []).map((api) => ({ id: api.id, name: apiName(api), isDownloaded: true })),
      ] as ModelItem[],
      local: orderEngines(local, [], RECOMMENDED_TRANSLATION_MODELS),
      inpaint: sorted(INPAINT_TIER_CATALOG.map(tier), 'lama-koharu'),
      color: sorted(COLOR_TIER_CATALOG.map(tier), 'none').map((m) => ({ ...m, removable: m.id !== 'none' })),
      ocr: sorted(OCR_TIER_CATALOG.map(tier), DEFAULT_OCR_TIER_ID).map((m) => ({ ...m, removable: m.id !== DEFAULT_OCR_TIER_ID })),
      bubble: (['neural', 'heuristic', 'off'] as const).map((id): ModelItem => ({
        id, ...BUBBLE_LABELS[id], isDownloaded: id !== 'neural' || ready.has(BUBBLE_FILE), file: id === 'neural' ? BUBBLE_FILE : undefined,
      })),
    };
  }, [ready, state]);

  return { lists, downloads, notice, download, remove };
}
export type Models = ReturnType<typeof useModels>;
