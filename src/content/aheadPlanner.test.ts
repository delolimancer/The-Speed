import { afterEach, describe, expect, it } from 'vitest';
import { createHiddenPageTarget, planPagesAhead } from './aheadPlanner';

type Box = { x: number; y: number; w: number; h: number };
const page = ({ x, y, w, h }: Box) => {
  const surfaceElement = document.createElement('img');
  surfaceElement.getBoundingClientRect = () => ({ left: x, top: y, right: x + w, bottom: y + h, width: w, height: h } as DOMRect);
  document.body.appendChild(surfaceElement);
  return { surfaceElement };
};
afterEach(() => document.body.replaceChildren());

describe('planPagesAhead', () => {
  it('returns the pages after the last visible one in document order', () => {
    const pages = [0, 1, 2, 3, 4].map((i) => page({ x: 0, y: (i - 1) * 900, w: 700, h: 880 }));
    const { visible, ahead } = planPagesAhead([pages[4], pages[1], pages[3], pages[0], pages[2]], 2, 1200, 800);
    expect(visible).toEqual([pages[1]]);
    expect(ahead).toEqual([pages[2], pages[3]]);
  });

  it('starts with the first page when the reader is still above it', () => {
    const pages = [1, 2].map((i) => page({ x: 0, y: i * 900, w: 700, h: 880 }));
    expect(planPagesAhead(pages, 5, 1200, 800)).toEqual({ visible: [], ahead: pages });
  });

  it('skips thumbnails and detached pages', () => {
    const [first, thumb, gone, next] = [0, 900, 1000, 2000].map((y, i) => page({ x: 0, y, w: i === 1 ? 160 : 700, h: i === 1 ? 160 : 880 }));
    gone.surfaceElement.remove();
    expect(planPagesAhead([first, thumb, gone, next], 3, 1200, 800).ahead).toEqual([next]);
  });
});

describe('createHiddenPageTarget', () => {
  it('accepts only downloaded pages that are not displayed', () => {
    const { surfaceElement: img } = page({ x: 0, y: 0, w: 0, h: 0 });
    img.src = 'https://reader.test/2.jpg';
    Object.defineProperty(img, 'naturalWidth', { value: 1080 });
    Object.defineProperty(img, 'naturalHeight', { value: 1600 });
    img.checkVisibility = () => false;
    expect(createHiddenPageTarget(img)).toMatchObject({ kind: 'img', srcUrl: 'https://reader.test/2.jpg' });
    img.checkVisibility = () => true;
    expect(createHiddenPageTarget(img)).toBeNull();
  });
});
