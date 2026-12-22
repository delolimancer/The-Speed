/** @param n - How many. @param one - The word for one of them. @returns "1 page", "2 pages". */
export const plural = (n: number, one: string): string => `${n} ${one}${n === 1 ? '' : 's'}`;
