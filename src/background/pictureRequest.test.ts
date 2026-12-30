import { describe, expect, it, vi } from 'vitest';
import { askUntilGiven, frameOf, rememberFrame } from './pictureRequest';

const answer = (status: number) => vi.fn(async () => new Response(null, { status }));

describe('askUntilGiven', () => {
  it('asks once when the usual way is accepted', async () => {
    const usual = answer(200), other = answer(200);
    const response = await askUntilGiven('https://a.test/1.jpg', [{ name: 'page', ask: usual }, { name: 'none', ask: other }]);
    expect(response.status).toBe(200);
    expect(other).not.toHaveBeenCalled();
  });

  it('asks in the other ways when refused, and starts with the accepted one for the next page of that host', async () => {
    const usual = answer(403), cookies = answer(401), none = answer(200);
    const ways = [{ name: 'page', ask: usual }, { name: 'cookies', ask: cookies }, { name: 'none', ask: none }];
    expect((await askUntilGiven('https://b.test/1.jpg', ways)).status).toBe(200);
    expect((await askUntilGiven('https://b.test/2.jpg', ways)).status).toBe(200);
    expect(usual).toHaveBeenCalledTimes(1);
    expect(cookies).toHaveBeenCalledTimes(1);
    expect(none).toHaveBeenCalledTimes(2);
  });

  it('does not ask again for a picture that is missing or a server that is down', async () => {
    const other = answer(200);
    expect((await askUntilGiven('https://c.test/1.jpg', [{ name: 'page', ask: answer(404) }, { name: 'none', ask: other }])).status).toBe(404);
    await expect(askUntilGiven('https://c.test/2.jpg', [{ name: 'page', ask: async () => { throw new TypeError('offline'); } }, { name: 'none', ask: other }])).rejects.toThrow('offline');
    expect(other).not.toHaveBeenCalled();
  });

  it('reports the first refusal when every way is refused', async () => {
    const ways = [{ name: 'page', ask: answer(403) }, { name: 'cookies', ask: async () => { throw new TypeError('blocked'); } }, { name: 'none', ask: answer(401) }];
    expect((await askUntilGiven('https://d.test/1.jpg', ways)).status).toBe(403);
  });
});

describe('rememberFrame', () => {
  it('keeps the address of an embedded reader only', () => {
    rememberFrame('https://cdn.test/1.jpg', { frameId: 4, url: 'https://reader.test/embed' });
    rememberFrame('https://cdn.test/2.jpg', { frameId: 0, url: 'https://site.test/' });
    rememberFrame('https://cdn.test/3.jpg', { frameId: 5, url: 'about:srcdoc' });
    expect(['1', '2', '3'].map((n) => frameOf(`https://cdn.test/${n}.jpg`))).toEqual(['https://reader.test/embed', undefined, undefined]);
  });
});
