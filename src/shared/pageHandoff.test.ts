import { beforeEach, describe, expect, it, vi } from 'vitest';

/** Delivers to every other channel of the same name on the next task, as between two extension contexts. */
class FakeChannel {
  static open: FakeChannel[] = [];
  onmessage: ((event: { data: unknown }) => void) | null = null;
  readonly name: string;
  constructor(name: string) {
    this.name = name;
    FakeChannel.open.push(this);
  }
  postMessage(data: unknown): void {
    for (const other of FakeChannel.open) if (other !== this && other.name === this.name) setTimeout(() => other.onmessage?.({ data }), 0);
  }
}

describe('page hand-over', () => {
  beforeEach(() => {
    vi.resetModules();
    FakeChannel.open = [];
    vi.stubGlobal('BroadcastChannel', FakeChannel);
  });

  it('brings a page to its own job, before or after it is asked for', async () => {
    const { handPageOver, receivePages, takePage } = await import('./pageHandoff');
    receivePages();
    const [a, b] = [new Blob(['a']), new Blob(['b'])];
    const asked = takePage(1, 200);
    expect(handPageOver(2, b)).toBe(true);
    expect(handPageOver(1, a)).toBe(true);
    expect(await asked).toBe(a);
    expect(await takePage(2, 200)).toBe(b);
    expect(await takePage(2, 0)).toBeNull();
  });

  it('gives up after the wait, and without a channel, so that the database is asked', async () => {
    const { handPageOver, receivePages, takePage } = await import('./pageHandoff');
    receivePages();
    expect(await takePage(3, 10)).toBeNull();
    vi.resetModules();
    vi.stubGlobal('BroadcastChannel', undefined);
    const without = await import('./pageHandoff');
    without.receivePages();
    expect(without.handPageOver(4, new Blob(['x']))).toBe(false);
    expect(await without.takePage(4, 200)).toBeNull();
    void handPageOver;
  });
});
