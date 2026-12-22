import { X } from 'lucide-react';
import type { PopupState } from '../../shared/types';
import type { Models } from '../useModels';
import { Screen } from '../ui';

/** Which translators are tried, in order, when the one in use fails. */
export default function FallbackScreen({ state, update, models, onBack }: { state: PopupState; update: (p: Partial<PopupState>) => void; models: Models; onBack: () => void }) {
  const all = [...models.lists.services, ...models.lists.local.filter((m) => m.isDownloaded && !m.blocked)];
  const chain = state.fallbackChain;
  const used = new Set([state.activeEngineId, ...chain]);
  const next = all.find((m) => !used.has(m.id));
  const set = (fallbackChain: string[]) => update({ fallbackChain });
  return (
    <Screen title="If the translator fails" onBack={onBack}>
      <div className="pad">
        <p>If {all.find((m) => m.id === state.activeEngineId)?.name ?? 'the translator'} fails, try these in order:</p>
        {chain.length === 0 ? <p className="quiet">No backups yet. A page that fails stops there, and you can try it again.</p> : null}
        {chain.map((id, i) => (
          <div className="line" key={id}>
            <span className="mono">{i + 1}</span>
            <select className="grow" aria-label={`Backup ${i + 1}`} value={id} onChange={(e) => set(chain.map((c, k) => (k === i ? e.target.value : c)))}>
              {all.filter((m) => m.id === id || !used.has(m.id)).map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
            </select>
            <button type="button" className="icon" aria-label={`Remove backup ${i + 1}`} onClick={() => set(chain.filter((_, k) => k !== i))}><X size={16} aria-hidden /></button>
          </div>
        ))}
        <button type="button" className="btn" disabled={!next} onClick={() => next && set([...chain, next.id])}>{next ? 'Add a backup' : 'No other translators to add'}</button>
      </div>
    </Screen>
  );
}
