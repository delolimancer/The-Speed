import { useEffect, useState } from 'react';
import { normalizeDomain } from '../shared/siteRules';

/** The tab under the popup: 'closed' pages belong to the browser, 'stale' ones were open before the extension was. */
export interface ActivePage { id?: number; url: string; domain: string; reach: 'checking' | 'ok' | 'stale' | 'closed'; translated: number }

/**
 * Sends a request to the page under the popup (its top frame only: the frames run the same script).
 *
 * @param tabId - The tab.
 * @param type - Request.
 * @param payload - Its data.
 * @returns The answer; rejects when no script answers there.
 */
export function askPage<T>(tabId: number, type: string, payload?: object): Promise<T> {
  return chrome.tabs.sendMessage(tabId, { type, target: 'content', source: 'popup', request: true, ...(payload ? { payload } : {}) }, { frameId: 0 });
}

const POLL_MS = 2000;

/** @returns The tab under the popup, kept up to date while the popup is open. */
export function useActiveTab(): ActivePage {
  const [page, setPage] = useState<ActivePage>({ url: '', domain: '', reach: 'checking', translated: 0 });
  useEffect(() => {
    let here = true;
    const look = async () => {
      const [tab] = await chrome.tabs.query({ active: true, currentWindow: true }).catch(() => []);
      const url = tab?.url ?? '';
      let reach: ActivePage['reach'] = /^(https?|file):/.test(url) ? 'stale' : 'closed';
      let translated = 0;
      if (tab?.id !== undefined) {
        const status = await askPage<{ total?: number }>(tab.id, 'GET_CHAPTER_ZIP_STATUS').catch(() => null);
        if (status) { reach = 'ok'; translated = status.total ?? 0; }
      }
      if (here) setPage({ id: tab?.id, url, domain: /^https?:/.test(url) ? normalizeDomain(url) : '', reach, translated });
    };
    void look();
    const timer = setInterval(look, POLL_MS);
    return () => { here = false; clearInterval(timer); };
  }, []);
  return page;
}
