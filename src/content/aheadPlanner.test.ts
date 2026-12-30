import { afterEach, describe, expect, it } from 'vitest';
import { createHiddenPageTarget, inReadingOrder, planPagesAhead } from './aheadPlanner';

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

describe('inReadingOrder', () => {
  const beside = (...lefts: number[]) => lefts.map((x) => page({ x, y: 0, w: 500, h: 800 }));

  it('puts the pages to come before the ones already passed in a reader that turns to the left', () => {
    // Document order is reading order: 1 and 2 were passed, 3 and 4 are open, 5 and 6 follow on the left.
    const [p1, p2, p3, p4, p5, p6] = beside(1900, 1300, 610, 100, -600, -1200);
    expect(inReadingOrder([p1, p2, p6, p5, p4, p3], 1200, 800)).toEqual([p3, p4, p5, p6, p2, p1]);
  });

  it('does the same in a reader that turns to the right', () => {
    const [p1, p2, p3, p4] = beside(-1100, -550, 100, 1250);
    expect(inReadingOrder([p1, p2, p3, p4], 1200, 800)).toEqual([p3, p4, p2, p1]);
  });

  it('goes down a strip, whatever the order of its elements', () => {
    // Long lists reuse their elements, so the document may hold them in any order.
    const [below, open, above, further] = [900, 0, -900, 1800].map((y) => page({ x: 0, y, w: 700, h: 880 }));
    expect(inReadingOrder([below, open, above, further], 1200, 800)).toEqual([open, below, further, above]);
  });

  it('does not take a page for open that only touches the edge of the screen', () => {
    const [passed, open, next] = beside(1198, 600, -500);
    expect(inReadingOrder([passed, next, open], 1200, 800)).toEqual([open, next, passed]);
  });

  it('is not misled by pictures around the reader', () => {
    // Markup order: a logo above, the pages, and a cover below that reaches into the screen.
    const logo = page({ x: 1000, y: 0, w: 60, h: 40 });
    const [passed, open, next] = beside(1210, 350, -510);
    const cover = page({ x: 400, y: 740, w: 300, h: 300 });
    const order = inReadingOrder([logo, passed, open, next, cover], 1200, 800);
    expect(order.slice(-2)).toEqual([next, passed]);
  });

  it('takes the nearest page first while none is on screen, and leaves out detached ones', () => {
    const [far, near, gone] = beside(2600, 1300, 100);
    gone.surfaceElement.remove();
    expect(inReadingOrder([far, near, gone], 1200, 800)).toEqual([near, far]);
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
