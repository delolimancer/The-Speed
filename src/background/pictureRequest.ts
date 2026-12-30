/**
 * Asking a picture host for a page the way the site itself did.
 *
 * Hosts that guard their pictures look at who asks: most want the address of the reader page, some want none at all
 * (the site marks its pictures `referrerpolicy="no-referrer"`), a reader embedded from another site names its own frame,
 * and sites with a login want the cookies the tab already sends. The page is on screen, so one of these ways was accepted.
 */

/** Answers that refuse who asks, not the picture. */
const REFUSED = new Set([401, 403]);

/** The way each host accepted last, so that a chapter is not refused page by page. */
const acceptedWays = new Map<string, string>();
const MAX_HOSTS = 200;

/** One way to ask; the name is what is remembered for the host. */
export interface WayToAsk {
  name: string;
  ask: () => Promise<Response>;
}

/**
 * Asks in the given ways, the one this host accepted before first, until one is not refused.
 *
 * @param url - Address of the picture.
 * @param ways - Ways to ask, the usual one first.
 * @returns The picture, or the first refusal when every way was refused.
 */
export async function askUntilGiven(url: string, ways: readonly WayToAsk[]): Promise<Response> {
  const host = new URL(url).host;
  const known = ways.find((way) => way.name === acceptedWays.get(host));
  let refusal: Response | undefined;
  for (const way of known ? [known, ...ways.filter((other) => other !== known)] : ways) {
    let response: Response;
    try {
      response = await way.ask();
    } catch (error) {
      if (refusal) continue; // the refusal says more than a broken second attempt
      throw error;
    }
    if (REFUSED.has(response.status)) {
      refusal ??= response;
      continue;
    }
    if (response.ok) {
      acceptedWays.delete(host);
      acceptedWays.set(host, way.name);
      if (acceptedWays.size > MAX_HOSTS) acceptedWays.delete(acceptedWays.keys().next().value!);
    }
    return response;
  }
  return refusal!;
}

/** Frames that asked for a picture, by its address: a reader embedded in a page of another site. */
const frames = new Map<string, string>();
const MAX_FRAMES = 400;

/** Notes the frame a picture is shown in, unless it is the tab's own page. */
export function rememberFrame(srcUrl: string, sender: { frameId?: number; url?: string }): void {
  if (!sender.frameId || !sender.url || !/^https?:/.test(sender.url) || !/^https?:/.test(srcUrl)) return;
  frames.delete(srcUrl);
  frames.set(srcUrl, sender.url);
  if (frames.size > MAX_FRAMES) frames.delete(frames.keys().next().value!);
}

/** The address of the embedded frame that shows this picture, if it is in one. */
export const frameOf = (srcUrl: string): string | undefined => frames.get(srcUrl);
