/**
 * Pictures downloaded for the pipeline, so that one needed by two jobs is downloaded once.
 *
 * The pictures of a strip are looked at together with their neighbours (offscreen/services/pageSeams.ts). A neighbour is
 * usually the next page in the queue anyway: its own job then takes what is here.
 */
type Load = (url: string, tabId?: number) => Promise<Blob>;

export class PictureStore {
  private readonly pictures = new Map<string, { blob: Promise<Blob>; taken: boolean }>();
  private readonly load: Load;
  private readonly limit: number;

  /**
   * @param load - Downloads a picture.
   * @param limit - How many are kept; a strip needs the page, both neighbours and a few of the next pages.
   */
  constructor(load: Load, limit = 14) {
    this.load = load;
    this.limit = limit;
  }

  private fetch(url: string, tabId: number | undefined, taken: boolean): Promise<Blob> {
    const blob = this.load(url, tabId);
    this.pictures.delete(url);
    this.pictures.set(url, { blob, taken });
    blob.catch(() => { if (this.pictures.get(url)?.blob === blob) this.pictures.delete(url); });
    if (this.pictures.size > this.limit) this.pictures.delete(this.pictures.keys().next().value!);
    return blob;
  }

  /** The picture of a job. Asked for a second time it is downloaded again: the first one may have been broken. */
  own(url: string, tabId?: number): Promise<Blob> {
    const known = this.pictures.get(url);
    if (!known || known.taken) return this.fetch(url, tabId, true);
    known.taken = true;
    return known.blob;
  }

  /** The picture above or below that of a job. */
  beside(url: string, tabId?: number): Promise<Blob> {
    return this.pictures.get(url)?.blob ?? this.fetch(url, tabId, false);
  }
}
