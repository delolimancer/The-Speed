// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { askWithNeighbours, forgetRequests } from './stripNeighbours';

const url = (n: number | string) => `https://cdn.test/${n}.jpg`;
/** Pictures below each other; `gap` is the room above each. */
function strip(pictures: { n: number | string; height?: number; width?: number; gap?: number; loaded?: boolean }[]): HTMLImageElement[] {
  document.body.innerHTML = '';
  let top = 0;
  return pictures.map(({ n, height = 1200, width = 800, gap = 0, loaded = true }) => {
    const img = document.createElement('img');
    if (loaded) img.src = url(n); else img.setAttribute('data-src', url(n));
    Object.defineProperty(img, 'naturalWidth', { value: loaded ? width : 0 });
    top += gap;
    vi.spyOn(img, 'getBoundingClientRect').mockReturnValue({ left: 100, right: 100 + width, width, top, bottom: top + height, height } as DOMRect);
    top += height;
    document.body.append(img);
    return img;
  });
}
const never = () => false;

describe('askWithNeighbours', () => {
  beforeEach(forgetRequests);

  it('names the pictures directly above and below, loaded or not', () => {
    const [first, second] = strip([{ n: 1 }, { n: 2 }, { n: 3, height: 0, width: 0, loaded: false }]);
    expect(askWithNeighbours(first, url(1), true, never)).toEqual({ below: url(2) });
    expect(askWithNeighbours(second, url(2), true, never)).toEqual({ above: url(1), below: url(3) });
  });

  it('knows pages apart from a strip, and passes over icons', () => {
    const [first, , , second] = strip([{ n: 1 }, { n: 'heart', width: 24, height: 2 }, { n: 'star', width: 24, height: 2 }, { n: 2 }, { n: 3, gap: 40 }, { n: 4, width: 700 }]);
    expect(askWithNeighbours(first, url(1), true, never)).toEqual({ below: url(2) });
    expect(askWithNeighbours(second, url(2), true, never)).toEqual({ above: url(1) });
  });

  it('leaves out a neighbour that was translated without this picture', () => {
    const [first, second] = strip([{ n: 1 }, { n: 2 }]);
    expect(askWithNeighbours(first, url(1), false, never)).toEqual({}); // by hand: nothing says the next one follows
    expect(askWithNeighbours(second, url(2), true, never)).toEqual({});
    forgetRequests();
    expect(askWithNeighbours(second, url(2), true, (address) => address === url(1))).toEqual({});
  });

  it('asks again with the same neighbours when a picture is repeated by hand', () => {
    const [first, second] = strip([{ n: 1 }, { n: 2 }]);
    askWithNeighbours(first, url(1), true, never);
    askWithNeighbours(second, url(2), true, never);
    expect(askWithNeighbours(second, url(2), false, () => true)).toEqual({ above: url(1) });
  });

  it('has nothing to say about pages that are not pictures', () => {
    expect(askWithNeighbours(document.createElement('canvas'), url(1), true, never)).toEqual({});
    expect(askWithNeighbours(null, url(1), true, never)).toEqual({});
  });
});
