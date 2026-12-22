import { useEffect, useState } from 'react';
import type { PopupState } from '../shared/types';
import { APP_NAME } from '../shared/brand';
import { isDomainDisabled } from '../shared/siteRules';
import { HAS_ONEOCR_MODEL } from '../shared/bundle';
import { NATIVE_ENGINE } from '../shared/variant';
import { NATIVE_ENGINE_URL } from '../offscreen/engines/native/nativeEngine';
import { isLlmGpuAvailable, isWebLlmModel } from '../shared/utils/hardwareUtils';
import { askPage, type ActivePage } from './activeTab';
import { apiName, languageChoices, languageName, MODEL_LABELS } from './labels';
import { Switch } from './ui';

type Update = (patch: Partial<PopupState>) => void;
const ENGINE_POLL_MS = 3000;

/** @returns 'gpu' / 'cpu' when the native engine answers, 'off' when it does not, null before the first answer. */
function useNativeEngine(): 'gpu' | 'cpu' | 'off' | null {
  const [status, setStatus] = useState<'gpu' | 'cpu' | 'off' | null>(null);
  useEffect(() => {
    let here = true;
    const look = () => fetch(`${NATIVE_ENGINE_URL}/v1/health`, { cache: 'no-store', signal: AbortSignal.timeout(1000) })
      .then((r) => r.json()).then((j) => (j.cuda ? 'gpu' : 'cpu') as 'gpu' | 'cpu').catch(() => 'off' as const).then((s) => { if (here) setStatus(s); });
    void look();
    const timer = setInterval(look, ENGINE_POLL_MS);
    return () => { here = false; clearInterval(timer); };
  }, []);
  return status;
}

function LanguageSelect({ side, value, onChange }: { side: 'source' | 'target'; value: string; onChange: (id: string) => void }) {
  const { common, rest } = languageChoices(side);
  return (
    <label className="field">
      <span>{side === 'source' ? 'From' : 'To'}</span>
      <select value={value} onChange={(e) => onChange(e.target.value)}>
        <optgroup label="Common">{common.map((id) => <option key={id} value={id}>{languageName(id)}</option>)}</optgroup>
        <optgroup label="Other">{rest.map((id) => <option key={id} value={id}>{languageName(id)}</option>)}</optgroup>
      </select>
    </label>
  );
}

/** What the page under the popup needs: switch it on, languages, the translator, the reader, the crop. */
export default function HomeTab({ state, update, page, onMore }: { state: PopupState; update: Update; page: ActivePage; onMore: () => void }) {
  const engine = useNativeEngine();
  const siteOff = isDomainDisabled(page.url, state.disabledDomains);
  const usable = state.isExtensionEnabled && !siteOff;
  const reachable = usable && page.reach === 'ok';
  const needsGpu = isWebLlmModel(state.activeEngineId) && !isLlmGpuAvailable(state) && state.webgpuSupported !== null;

  const send = async (type: string) => {
    if (page.id === undefined) return;
    await askPage(page.id, type).then(() => window.close()).catch((error) => console.warn(`[Popup] ${type} was not received:`, error));
  };

  return (
    <div className="pad">
      {page.domain ? (
        <div className="line site">
          <span className="grow cut" title={page.domain}>{page.domain}</span>
          <button type="button" className="link" disabled={!state.isExtensionEnabled}
            onClick={() => update({ disabledDomains: siteOff ? state.disabledDomains.filter((d) => !isDomainDisabled(page.url, [d])) : [...state.disabledDomains, page.domain] })}>
            {siteOff ? 'Turn on for this site' : 'Turn off for this site'}
          </button>
        </div>
      ) : null}

      {usable && page.reach === 'stale' ? (
        <div className="note"><span>Reload this page so that {APP_NAME} can work on it.</span>
          <button type="button" className="btn small" onClick={() => { if (page.id !== undefined) void chrome.tabs.reload(page.id); }}>Reload page</button></div>
      ) : null}
      {usable && page.reach === 'closed' ? <div className="note">The browser does not let extensions run on this page. Open a comic page and try again.</div> : null}

      <div className={usable ? 'line' : 'line off'}>
        <span className="grow">Translate automatically<span className="quiet" style={{ display: 'block' }}>Translates pages as they come into view</span></span>
        <Switch checked={state.isAuto} label="Translate automatically" onChange={(isAuto) => update({ isAuto })} />
      </div>

      <div className="pair">
        <LanguageSelect side="source" value={state.sourceLang} onChange={(sourceLang) => update({ sourceLang })} />
        <LanguageSelect side="target" value={state.targetLang} onChange={(targetLang) => update({ targetLang })} />
      </div>

      <div className="field">
        <span id="translator">Translate with</span>
        <select aria-labelledby="translator" value={state.activeEngineId} onChange={(e) => update({ activeEngineId: e.target.value, fallbackChain: state.fallbackChain.filter((id) => id !== e.target.value) })}>
          <option value="gg-translate">{MODEL_LABELS['gg-translate'].name}</option>
          {state.customApis.map((api) => <option key={api.id} value={api.id}>{apiName(api)}</option>)}
          {isWebLlmModel(state.activeEngineId) ? <option value={state.activeEngineId}>{state.activeEngineId}</option> : null}
        </select>
        {state.customApis.length === 0 ? <button type="button" className="link quiet" onClick={onMore}>Add DeepL or another API</button> : null}
      </div>
      {needsGpu ? (
        <div className="note bad"><span>This translator needs the graphics card, which is turned off.</span>
          <button type="button" className="btn small" onClick={() => update({ webgpuMaster: true, webgpuOverrides: { ...state.webgpuOverrides, llm: true } })}>Turn on</button></div>
      ) : null}

      <div style={{ display: 'grid', gap: 8 }}>
        <button type="button" className="btn main split" disabled={!reachable} onClick={() => void send('OPEN_CHAPTER_READER')}>
          Read the whole chapter<span className="quiet">{page.translated > 0 ? `${page.translated} translated` : 'Alt+Shift+M'}</span>
        </button>
        <button type="button" className="btn split" disabled={!reachable} onClick={() => void send('START_AREA_SELECTION')}>
          Select an area to translate<span className="quiet">Alt+Shift+X</span>
        </button>
      </div>

      {/* The engine cannot be built without the OneOCR model, so a build without it does not ask for the engine. */}
      {NATIVE_ENGINE && engine && (HAS_ONEOCR_MODEL || engine !== 'off') ? (
        <p className="quiet" role="status">
          {engine === 'off'
            ? <>The fast engine is not running, so pages take longer. Open <b>start-engine.cmd</b> in the extension's folder.</>
            : `The fast engine is running on the ${engine === 'gpu' ? 'graphics card' : 'processor'}.`}
        </p>
      ) : null}
    </div>
  );
}
