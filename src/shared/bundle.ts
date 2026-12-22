/**
 * What this build carries. Two things may not be passed on and are left out of the public source: Microsoft's OneOCR
 * model and the comic fonts that are sold. vite.config.ts looks whether their files are there; tests count them as there.
 */

/** public/oneocr/model holds the OneOCR model. Without it PaddleOCR reads the pages. */
export const HAS_ONEOCR_MODEL: boolean = import.meta.env.VITE_HAS_ONEOCR_MODEL !== '0';

/** public/fonts holds Wild Words, Anime Ace and MTO Comic. Without them Patrick Hand SC is the comic font. */
export const HAS_COMIC_FONTS: boolean = import.meta.env.VITE_HAS_COMIC_FONTS !== '0';
