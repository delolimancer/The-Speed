/** The three switches that decide how pages are made fast. */

/** Use the native engine (native/engine/thespeed_engine.exe) when it answers on 127.0.0.1. */
export const NATIVE_ENGINE: boolean = true;

/** Pages after the last visible one that automatic mode translates in advance (0: only what is within two screens). */
export const AHEAD_PAGES: number = 0;

/** Show a page that was translated before, with the same settings, from the history database instead of redoing it. */
export const RESULT_CACHE: boolean = false;
