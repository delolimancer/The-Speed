import { useState, type ReactNode } from 'react';
import { Trash2 } from 'lucide-react';
import type { ModelCategory } from '../shared/types';
import type { ModelItem, Models } from './useModels';

/** @param status - Status text of the download manager. @returns What the list shows. */
function downloadText(status: string, progress: number): string {
  if (/^failed/i.test(status)) return `Download failed: ${status.replace(/^failed:\s*/i, '')}`;
  if (/queued/i.test(status)) return 'Waiting to download';
  return `Downloading ${Math.round(progress * 100)}%`;
}

/**
 * A list of engines of which one is in use. Those that need files offer a download, and can be removed again.
 *
 * @param props - Items, the chosen id, and what to do on a choice; `tools` adds controls to a line.
 * @returns The list.
 */
export function ModelList({ items, active, label, category, models, onPick, tools }: {
  items: ModelItem[]; active: string; label: string; category: ModelCategory; models: Models;
  onPick: (id: string) => void; tools?: (item: ModelItem) => ReactNode;
}) {
  const [asking, setAsking] = useState<string | null>(null);
  return (
    <ul className="choices" role="radiogroup" aria-label={label}>
      {items.map((item) => {
        const job = models.downloads[item.file ?? item.id];
        const failed = job && /^failed/i.test(job.status);
        const busy = job && !item.isDownloaded && !failed && job.progress < 1;
        return (
          <li key={item.id}>
            <div className="choice">
              <button type="button" role="radio" className="pick" aria-checked={item.id === active} disabled={!item.isDownloaded || Boolean(item.blocked)} onClick={() => onPick(item.id)}>
                <span className="dot" aria-hidden />
                <span className="grow">
                  <span className="title cut">{item.name}</span>
                  {job && !item.isDownloaded
                    ? <span className={failed ? 'quiet bad' : 'quiet'}>{downloadText(job.status, job.progress)}</span>
                    : item.blocked && item.isDownloaded ? <span className="quiet">{item.blocked}</span>
                      : item.note ? <span className="quiet">{item.note}</span> : null}
                </span>
              </button>
              {!item.isDownloaded && !busy
                ? <button type="button" className="btn small" aria-label={`Download ${item.name}`} onClick={() => void models.download(item, category)}>{failed ? 'Try again' : 'Download'}</button> : null}
              {item.removable && item.isDownloaded
                ? <button type="button" className="icon" aria-label={`Remove ${item.name}`} aria-expanded={asking === item.id} onClick={() => setAsking(asking === item.id ? null : item.id)}><Trash2 size={16} aria-hidden /></button> : null}
              {tools?.(item)}
            </div>
            {busy ? <div className="bar" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(job.progress * 100)} aria-label={`Downloading ${item.name}`}><i style={{ width: `${job.progress * 100}%` }} /></div> : null}
            {asking === item.id ? (
              <Confirm text={`Remove ${item.name} from this computer? You can download it again later.`} action="Remove" onCancel={() => setAsking(null)}
                onConfirm={() => { setAsking(null); void models.remove(item, category); }} />
            ) : null}
          </li>
        );
      })}
    </ul>
  );
}

/** @param props - The question and both answers. @returns A question under the line it is about. */
export function Confirm({ text, action, onConfirm, onCancel }: { text: string; action: string; onConfirm: () => void; onCancel: () => void }) {
  return (
    <div className="ask" role="alert">
      <span>{text}</span>
      <span className="line">
        <button type="button" className="btn small" onClick={onConfirm}>{action}</button>
        <button type="button" className="btn small" autoFocus onClick={onCancel}>Cancel</button>
      </span>
    </div>
  );
}
