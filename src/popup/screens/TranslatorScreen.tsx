import { useState } from 'react';
import { Pencil, Trash2 } from 'lucide-react';
import type { CustomApiConfig, PopupState } from '../../shared/types';
import { Confirm, ModelList } from '../ModelList';
import { Screen } from '../ui';
import { apiName } from '../labels';
import type { Models } from '../useModels';
import ApiForm from './ApiForm';

/** The translator in use: Google, a service with the user's own key, or a model on this machine. */
export default function TranslatorScreen({ state, update, models, onBack }: { state: PopupState; update: (p: Partial<PopupState>) => void; models: Models; onBack: () => void }) {
  const [form, setForm] = useState<CustomApiConfig | 'new' | null>(null);
  const [asking, setAsking] = useState<CustomApiConfig | null>(null);
  const pick = (activeEngineId: string) => update({ activeEngineId, fallbackChain: state.fallbackChain.filter((id) => id !== activeEngineId) });

  const save = (api: CustomApiConfig) => {
    if (form === 'new') update({ customApis: [...state.customApis, api], activeEngineId: api.id }); // added to be used
    else update({ customApis: state.customApis.map((a) => (a.id === api.id ? api : a)) });
    setForm(null);
  };
  const remove = (api: CustomApiConfig) => {
    update({
      customApis: state.customApis.filter((a) => a.id !== api.id), fallbackChain: state.fallbackChain.filter((id) => id !== api.id),
      ...(state.activeEngineId === api.id ? { activeEngineId: 'gg-translate' } : {}),
    });
    setAsking(null);
  };

  if (form) return <Screen title={form === 'new' ? 'Add a service' : `Edit ${apiName(form)}`} onBack={() => setForm(null)}><ApiForm saved={form === 'new' ? undefined : form} onSave={save} onCancel={() => setForm(null)} /></Screen>;
  return (
    <Screen title="Translator" onBack={onBack}>
      <ModelList label="Translation services" items={models.lists.services} active={state.activeEngineId} category="translation" models={models} onPick={pick}
        tools={(item) => {
          const api = state.customApis.find((a) => a.id === item.id);
          return api ? (
            <>
              <button type="button" className="icon" aria-label={`Edit ${item.name}`} onClick={() => setForm(api)}><Pencil size={16} aria-hidden /></button>
              <button type="button" className="icon" aria-label={`Remove ${item.name}`} onClick={() => setAsking(api)}><Trash2 size={16} aria-hidden /></button>
            </>
          ) : null;
        }} />
      {asking ? <Confirm text={`Remove ${apiName(asking)} and its saved key?`} action="Remove" onConfirm={() => remove(asking)} onCancel={() => setAsking(null)} /> : null}
      <div className="foot"><button type="button" className="btn wide" onClick={() => setForm('new')}>Add DeepL or another API</button></div>
      {models.lists.local.length > 0 ? (
        <div className="group" style={{ borderTop: '1px solid var(--line)' }}>
          <h2>Models on this computer</h2>
          <p className="quiet" style={{ padding: '0 16px 8px' }}>They work offline, but are slower and take graphics memory.</p>
          {models.notice ? <p className="quiet" role="status" style={{ padding: '0 16px 8px' }}>{models.notice}</p> : null}
          <ModelList label="Models on this computer" items={models.lists.local} active={state.activeEngineId} category="translation" models={models} onPick={pick} />
        </div>
      ) : null}
    </Screen>
  );
}
