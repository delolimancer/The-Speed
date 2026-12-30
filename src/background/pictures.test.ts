import { describe, expect, it, vi } from 'vitest';
import { PictureStore } from './pictures';

const store = (limit?: number) => {
  const load = vi.fn(async (url: string) => new Blob([url]));
  return { load, pictures: new PictureStore(load, limit) };
};

describe('PictureStore', () => {
  it('downloads a picture once for its own job and its neighbours', async () => {
    const { load, pictures } = store();
    const beside = pictures.beside('2.jpg', 7);
    expect(await pictures.own('2.jpg', 7)).toBe(await beside);
    expect(await pictures.beside('2.jpg', 7)).toBe(await beside);
    expect(load).toHaveBeenCalledTimes(1);
    expect(load).toHaveBeenCalledWith('2.jpg', 7);
  });

  it('downloads anew when a job is repeated', async () => {
    const { load, pictures } = store();
    await pictures.own('1.jpg');
    await pictures.own('1.jpg');
    expect(load).toHaveBeenCalledTimes(2);
  });

  it('does not keep failures, and only a few pictures', async () => {
    const { load, pictures } = store(2);
    load.mockRejectedValueOnce(new Error('HTTP 503'));
    await expect(pictures.beside('1.jpg')).rejects.toThrow('503');
    await pictures.beside('1.jpg');
    expect(load).toHaveBeenCalledTimes(2);
    await pictures.beside('2.jpg');
    await pictures.beside('3.jpg');
    await pictures.beside('1.jpg');
    expect(load).toHaveBeenCalledTimes(5);
  });
});
