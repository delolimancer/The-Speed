import { describe, expect, it } from 'vitest';
import { ENGINE_DOWN_ERROR, formatCropTranslationError, isEngineGone, isQueueFullError } from './translationErrors';

describe('isQueueFullError', () => {
  it('matches the capacity reason emitted by the background', () => {
    expect(
      isQueueFullError('Translation queue is full. Please wait for current images to finish.')
    ).toBe(true);
    expect(isQueueFullError('Translation queue is at maximum capacity (3/3).')).toBe(true);
  });

  it('does not match unrelated pipeline errors', () => {
    expect(isQueueFullError('Offscreen document timed out')).toBe(false);
    expect(isQueueFullError(null)).toBe(false);
  });
});

describe('formatCropTranslationError', () => {
  it('tells the user to wait when the queue is full', () => {
    expect(
      formatCropTranslationError('Translation queue is full. Please wait for current images to finish.')
    ).toContain('queue is full');
  });

  it('asks for a page reload when the extension is unreachable', () => {
    expect(formatCropTranslationError('Could not establish connection. Receiving end does not exist.'))
      .toContain('Reload the page');
  });

  it('says what to do when the PC is out of memory', () => {
    expect(formatCropTranslationError(ENGINE_DOWN_ERROR)).toContain('Close some tabs');
    expect(isEngineGone('A listener indicated an asynchronous response by returning true, but the message channel closed before a response was received')).toBe(true);
    expect(isEngineGone('PROCESS_JOB made no progress for 60s (stall limit 60s)')).toBe(false);
  });

  it('falls back to a retry hint instead of showing internals', () => {
    expect(formatCropTranslationError('PROCESS_JOB failed: ONNX session crashed'))
      .toBe('Translation failed. Press "Translate this area" to try again.');
    expect(formatCropTranslationError(undefined))
      .toBe('Translation failed. Press "Translate this area" to try again.');
  });
});
