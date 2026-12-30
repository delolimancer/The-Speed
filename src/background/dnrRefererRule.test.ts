import { describe, expect, it } from 'vitest';
import { buildNoRefererRule, buildRefererRule } from './dnrRefererRule';

describe('buildNoRefererRule', () => {
  it('takes the Referer off one picture and outranks the rule of its host', () => {
    const rule = buildNoRefererRule(20009, 'https://cdn.example.com/chapter/01.webp?t=1#top');
    const host = buildRefererRule({ ruleId: 20010, requestUrl: 'https://cdn.example.com/chapter/02.webp', pageUrl: 'https://reader.test/' });

    expect(rule.condition.urlFilter).toBe('|https://cdn.example.com/chapter/01.webp?t=1|');
    expect(rule.condition.requestDomains).toEqual(['cdn.example.com']);
    expect(rule.action.requestHeaders).toEqual([{ header: 'Referer', operation: 'remove' }]);
    expect(rule.priority!).toBeGreaterThan(host!.priority!);
  });
});

describe('buildRefererRule', () => {
  it('scopes the rule to the request domain instead of a substring filter', () => {
    const rule = buildRefererRule({
      ruleId: 20001,
      requestUrl: 'https://cdn.example.com/chapter/01.webp',
      pageUrl: 'https://reader.test/chapter/1',
    });

    expect(rule).not.toBeNull();
    expect(rule!.condition.requestDomains).toEqual(['cdn.example.com']);
    expect(rule!.condition.urlFilter).toBeUndefined();
    expect(rule!.action.requestHeaders).toEqual([
      { header: 'Referer', operation: 'set', value: 'https://reader.test/chapter/1' },
    ]);
  });

  it('never matches a lookalike host embedded in a path or query string', () => {
    const rule = buildRefererRule({
      ruleId: 20002,
      requestUrl: 'https://cdn.example.com.attacker.test/cdn.example.com/01.webp',
      pageUrl: 'https://reader.test/chapter/1',
    });

    expect(rule!.condition.requestDomains).toEqual(['cdn.example.com.attacker.test']);
    expect(rule!.condition.urlFilter).toBeUndefined();
  });

  it('returns null for an unparseable URL instead of a catch-all rule', () => {
    expect(
      buildRefererRule({ ruleId: 20003, requestUrl: 'not a url', pageUrl: 'https://reader.test' })
    ).toBeNull();
  });
});
