import { StrictMode, useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import './popup.css';
import type { PopupState } from '../shared/types';
import { DEFAULT_POPUP_STATE } from '../shared/types';
import { STORAGE_KEYS } from '../shared/constants';
import { APP_NAME } from '../shared/brand';
import { isDomainDisabled } from '../shared/siteRules';
import { Switch } from './ui';
import HomeTab from './HomeTab';
import ChapterTab from './ChapterTab';
import SettingsTab from './SettingsTab';
import { useActiveTab } from './activeTab';

/** Milliseconds the graphics card check may take before the popup goes on without it. */
const GPU_PROBE_MS = 3000;
const TABS = [{ id: 'home', label: 'This page' }, { id: 'chapter', label: 'Chapter' }, { id: 'settings', label: 'Settings' }] as const;
type TabId = (typeof TABS)[number]['id'];

/**
 * Completes stored settings and keeps the nested graphics card switches.
 *
 * @param state - Settings from storage, or a change to them.
 * @returns Complete settings.
 */
export function completePopupState(state?: Partial<PopupState>): PopupState {
  return { ...DEFAULT_POPUP_STATE, ...(state ?? {}), webgpuOverrides: { ...DEFAULT_POPUP_STATE.webgpuOverrides, ...(state?.webgpuOverrides ?? {}) } };
}

/**
 * Asks whether the browser can use the graphics card. A miss is never stored: it would switch it off for good.
 *
 * @param force - Test again instead of using the last answer.
 * @returns True when it can.
 */
export async function probeGpu(force = false): Promise<boolean> {
  const answer = chrome.runtime.sendMessage({ type: 'CHECK_WEBGPU_SUPPORT', target: 'background', source: 'popup', request: true, ...(force ? { payload: { force: true } } : {}) })
    .then((r) => r?.status === 'success' && r.supported === true).catch(() => false);
  return Promise.race([answer, new Promise<boolean>((resolve) => setTimeout(() => resolve(false), GPU_PROBE_MS))]);
}

/** @returns The settings, the function that changes and stores them, and whether they have been read. */
function useSettings() {
  const [state, setState] = useState<PopupState>(() => completePopupState());
  const [loaded, setLoaded] = useState(false);
  const writes = useRef<Promise<void>>(Promise.resolve());
  useEffect(() => {
    let here = true;
    chrome.runtime.sendMessage({ type: 'GET_POPUP_STATE', target: 'background', source: 'popup', request: true })
      .then((s) => { if (here && s && typeof s === 'object') setState(completePopupState(s)); })
      .catch((error) => console.warn('[Popup] Settings could not be read:', error))
      .finally(async () => {
        if (!here) return;
        setLoaded(true);
        const known = (await chrome.storage.local.get(STORAGE_KEYS.WEBGPU_SUPPORTED))[STORAGE_KEYS.WEBGPU_SUPPORTED] === true;
        const webgpuSupported = known || await probeGpu();
        if (here) setState((s) => ({ ...s, webgpuSupported }));
      });
    const onChange = (changes: Record<string, chrome.storage.StorageChange>, area: string) => {
      const next = changes[STORAGE_KEYS.POPUP_STATE]?.newValue as Partial<PopupState> | undefined;
      if (area === 'local' && next) setState((s) => ({ ...completePopupState(next), webgpuSupported: next.webgpuSupported ?? s.webgpuSupported }));
    };
    chrome.storage.onChanged.addListener(onChange);
    return () => { here = false; chrome.storage.onChanged.removeListener(onChange); };
  }, []);

  const update = (patch: Partial<PopupState>) => setState((old) => {
    const next = completePopupState({ ...old, ...patch, webgpuOverrides: { ...old.webgpuOverrides, ...(patch.webgpuOverrides ?? {}) } });
    // One write after another, so that two quick changes cannot store an older state last.
    writes.current = writes.current
      .then(() => chrome.storage.local.set({ [STORAGE_KEYS.POPUP_STATE]: { ...next, webgpuSupported: next.webgpuSupported === true ? true : null } }))
      .catch((error) => console.error('[Popup] Settings could not be stored:', error));
    return next;
  });
  return { state, update, loaded };
}

export function PopupApp() {
  const { state, update, loaded } = useSettings();
  const [tab, setTab] = useState<TabId>('home');
  const page = useActiveTab();

  useEffect(() => { document.documentElement.classList.toggle('dark', state.isDark); }, [state.isDark]);
  if (!loaded) return null;

  const idle = !state.isExtensionEnabled || isDomainDisabled(page.url, state.disabledDomains);
  return (
    <div className="app">
      <header className="head">
        <h1 className="name">{APP_NAME}</h1>
        <div className="power">
          <span className="quiet">{state.isExtensionEnabled ? 'On' : 'Off'}</span>
          <Switch checked={state.isExtensionEnabled} label={`Turn on ${APP_NAME}`} onChange={(isExtensionEnabled) => update({ isExtensionEnabled })} />
        </div>
      </header>
      <div className="ruler" aria-hidden />
      <nav className="tabs" role="tablist" aria-label="Sections">
        {TABS.map((t) => <button key={t.id} type="button" role="tab" id={`tab-${t.id}`} aria-selected={t.id === tab} aria-controls="panel" onClick={() => setTab(t.id)}>{t.label}</button>)}
      </nav>
      <main className="sheet" id="panel" role="tabpanel" aria-labelledby={`tab-${tab}`} key={tab}>
        {tab === 'home' ? <HomeTab state={state} update={update} page={page} onMore={() => setTab('settings')} />
          : tab === 'chapter' ? <ChapterTab idle={idle} page={page} />
            : <SettingsTab state={state} update={update} probe={() => probeGpu(true)} />}
      </main>
    </div>
  );
}

const container = document.getElementById('root');
if (container) createRoot(container).render(<StrictMode><PopupApp /></StrictMode>);
