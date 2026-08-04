import { describe, expect, it } from 'vitest';
import { ClockError, analyzeStream, type StreamLog } from '../src/index.js';

/** A whitespace tokenizer. Deterministic, and it merges across frame boundaries the way BPE does. */
const words = (text: string): number => {
  const trimmed = text.trim();
  return trimmed === '' ? 0 : trimmed.split(/\s+/).length;
};

const role = { choices: [{ index: 0, delta: { role: 'assistant', content: '' }, finish_reason: null }] };
const content = (text: string) => ({ choices: [{ index: 0, delta: { content: text }, finish_reason: null }] });
const stop = { choices: [{ index: 0, delta: {}, finish_reason: 'stop' }] };
const usage = (completion: number, prompt = 20) => ({
  object: 'chat.completion.chunk',
  choices: [],
  usage: { completion_tokens: completion, prompt_tokens: prompt },
});
const PING = ': ping';

/**
 * Twelve tokens produced 25 ms apart, flushed by the transport in batches of
 * four, with a proxy heartbeat five milliseconds after each flush, and the
 * usage totals arriving after everything else. All three bugs at once.
 */
const batched = (): StreamLog => ({
  requestAt: 0,
  chunks: [
    { at: 500, frame: role },
    { at: 600, frame: content('a1 a2 a3 a4') },
    { at: 605, frame: PING },
    { at: 700, frame: content(' a5 a6 a7 a8') },
    { at: 705, frame: PING },
    { at: 800, frame: content(' a9 a10 a11 a12') },
    { at: 805, frame: PING },
    { at: 900, frame: stop },
    { at: 905, frame: usage(12) },
  ],
});

const anthropic = (): StreamLog => ({
  requestAt: 0,
  chunks: [
    { at: 40, frame: { type: 'message_start', message: { usage: { input_tokens: 55, output_tokens: 1 } } } },
    { at: 60, frame: { type: 'content_block_start', index: 0, content_block: { type: 'text', text: '' } } },
    { at: 300, frame: { type: 'ping' } },
    { at: 900, frame: { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'one two' } } },
    { at: 1000, frame: { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: ' three' } } },
    { at: 1010, frame: { type: 'content_block_stop', index: 0 } },
    { at: 1020, frame: { type: 'message_delta', delta: { stop_reason: 'end_turn' }, usage: { output_tokens: 3 } } },
    { at: 1025, frame: { type: 'message_stop' } },
  ],
});

describe('log validation', () => {
  it('refuses a log with no request send time', () => {
    expect(() => analyzeStream({ chunks: [{ at: 1, frame: role }] } as unknown as StreamLog)).toThrow(ClockError);
    try {
      analyzeStream({ chunks: [{ at: 1, frame: role }] } as unknown as StreamLog);
    } catch (error) {
      expect((error as ClockError).code).toBe('badTimestamp');
      expect((error as ClockError).message).toMatch(/queue wait and prefill/);
    }
  });

  it('refuses a non finite request send time', () => {
    expect(() => analyzeStream({ requestAt: Number.NaN, chunks: [{ at: 1, frame: role }] })).toThrow(/finite number/);
  });

  it('refuses an empty chunk list rather than reporting a stream with zero latency', () => {
    try {
      analyzeStream({ requestAt: 0, chunks: [] });
      throw new Error('should have thrown');
    } catch (error) {
      expect((error as ClockError).code).toBe('badLog');
    }
  });

  it('refuses a chunk that arrived before the request was sent', () => {
    try {
      analyzeStream({ requestAt: 100, chunks: [{ at: 90, frame: role }] });
      throw new Error('should have thrown');
    } catch (error) {
      expect((error as ClockError).code).toBe('nonMonotonic');
      expect((error as ClockError).message).toMatch(/the request send time/);
    }
  });

  it('refuses arrival times that go backwards and names both chunks', () => {
    const log: StreamLog = {
      requestAt: 0,
      chunks: [{ at: 100, frame: role }, { at: 400, frame: content('a') }, { at: 380, frame: content(' b') }],
    };
    expect(() => analyzeStream(log)).toThrow(/chunk 1 at 400/);
    expect(() => analyzeStream(log)).toThrow(/monotonic clock/);
  });

  it('refuses a non finite arrival time', () => {
    const log: StreamLog = { requestAt: 0, chunks: [{ at: 10, frame: role }, { at: Number.NaN, frame: content('a') }] };
    expect(() => analyzeStream(log)).toThrow(/not a finite number/);
  });

  it('refuses a chunk record with no arrival time at all', () => {
    const log = { requestAt: 0, chunks: [{ frame: role }] } as unknown as StreamLog;
    expect(() => analyzeStream(log)).toThrow(/at timestamp/);
  });

  it('refuses a close time that precedes the last frame', () => {
    const log: StreamLog = { ...batched(), closedAt: 100 };
    expect(() => analyzeStream(log)).toThrow(/cannot close before the last frame/);
  });

  it('refuses a non finite close time', () => {
    const log: StreamLog = { ...batched(), closedAt: Number.POSITIVE_INFINITY };
    expect(() => analyzeStream(log)).toThrow(/closedAt was Infinity/);
  });

  it('allows equal arrival times, because a coarse clock is not a broken one', () => {
    const log: StreamLog = {
      requestAt: 0,
      chunks: [
        { at: 100, frame: role },
        { at: 200, frame: content('a') },
        { at: 200, frame: content(' b') },
        { at: 300, frame: stop },
        { at: 310, frame: usage(2) },
      ],
    };
    expect(analyzeStream(log).interFrame?.count).toBe(1);
  });
});

describe('the first frame is not the first token', () => {
  it('marks the first token at the first frame that carried text, not at the first chunk', () => {
    const result = analyzeStream(batched(), { countTokens: words });
    expect(result.timing.timeToFirstTokenMs).toBe(600);
    expect(result.timing.timeToFirstFrameMs).toBe(500);
  });

  it('reports how far the naive mark understates the real one', () => {
    const result = analyzeStream(batched(), { countTokens: words });
    expect(result.naive.timeToFirstTokenMs).toBe(500);
    expect(result.naive.understatementMs).toBe(100);
    expect(result.timing.queueAndPreludeMs).toBe(100);
  });

  it('is not fooled by a keepalive that arrives before any content', () => {
    const log: StreamLog = {
      requestAt: 0,
      chunks: [
        { at: 5, frame: PING },
        { at: 200, frame: role },
        { at: 950, frame: content('finally here') },
        { at: 960, frame: stop },
        { at: 970, frame: usage(2) },
      ],
    };
    const result = analyzeStream(log, { countTokens: words });
    expect(result.timing.timeToFirstTokenMs).toBe(950);
    expect(result.naive.timeToFirstTokenMs).toBe(5);
    expect(result.naive.understatementMs).toBe(945);
  });

  it('does not start the clock on an Anthropic message_start envelope', () => {
    const result = analyzeStream(anthropic(), { countTokens: words });
    expect(result.timing.timeToFirstTokenMs).toBe(900);
    expect(result.timing.timeToFirstFrameMs).toBe(40);
    expect(result.naive.understatementMs).toBe(860);
  });

  it('starts the clock on reasoning when reasoning is counted', () => {
    const log: StreamLog = {
      requestAt: 0,
      chunks: [
        { at: 50, frame: role },
        { at: 400, frame: { choices: [{ index: 0, delta: { reasoning_content: 'think hard' } }] } },
        { at: 500, frame: content(' visible now') },
        { at: 600, frame: stop },
        { at: 610, frame: usage(4) },
      ],
    };
    expect(analyzeStream(log, { countTokens: words }).timing.timeToFirstTokenMs).toBe(400);
    expect(
      analyzeStream(log, { countTokens: words, includeReasoning: false }).timing.timeToFirstTokenMs,
    ).toBe(500);
  });

  it('finds a first token in a reply that is nothing but a tool call', () => {
    const log: StreamLog = {
      requestAt: 0,
      chunks: [
        { at: 10, frame: role },
        { at: 200, frame: { choices: [{ index: 0, delta: { tool_calls: [{ index: 0, function: { name: 'get' } }] } }] } },
        { at: 260, frame: { choices: [{ index: 0, delta: { tool_calls: [{ index: 0, function: { arguments: ' x y' } }] } }] } },
        { at: 300, frame: { choices: [{ index: 0, delta: {}, finish_reason: 'tool_calls' }] } },
        { at: 310, frame: usage(3) },
      ],
    };
    const result = analyzeStream(log, { countTokens: words });
    expect(result.timing.timeToFirstTokenMs).toBe(200);
    expect(result.frames.toolArguments).toBe(2);
  });

  it('refuses when nothing in the stream carried text', () => {
    const log: StreamLog = {
      requestAt: 0,
      chunks: [{ at: 10, frame: role }, { at: 20, frame: PING }, { at: 30, frame: stop }, { at: 40, frame: usage(0) }],
    };
    try {
      analyzeStream(log, { countTokens: words });
      throw new Error('should have thrown');
    } catch (error) {
      expect((error as ClockError).code).toBe('noTokenBearingFrames');
    }
  });

  it('refuses a tool only reply when tool arguments are switched off', () => {
    const log: StreamLog = {
      requestAt: 0,
      chunks: [
        { at: 10, frame: role },
        { at: 200, frame: { choices: [{ index: 0, delta: { tool_calls: [{ index: 0, function: { arguments: '{}' } }] } }] } },
        { at: 300, frame: { choices: [{ index: 0, delta: {}, finish_reason: 'tool_calls' }] } },
        { at: 310, frame: usage(1) },
      ],
    };
    expect(() => analyzeStream(log, { countTokens: words, includeToolArguments: false })).toThrow(
      /no first token/,
    );
  });
});

describe('one frame is not one token', () => {
  it('resolves a batched frame into the tokens it actually delivered', () => {
    const result = analyzeStream(batched(), { countTokens: words });
    expect(result.timeline.map((f) => f.tokens)).toEqual([4, 4, 4]);
    expect(result.batching.tokenBearingFrames).toBe(3);
    expect(result.batching.maxTokensInFrame).toBe(4);
    expect(result.batching.tokensPerFrameMean).toBe(4);
    expect(result.batching.batchedFrames).toBe(3);
    expect(result.batching.batchedTokenShare).toBe(1);
  });

  it('spreads each frame gap across the tokens that frame carried', () => {
    const result = analyzeStream(batched(), { countTokens: words });
    const perToken = result.perToken;
    expect(perToken).not.toBeNull();
    expect(perToken?.amortized.count).toBe(8);
    expect(perToken?.amortized.meanMs).toBe(25);
    expect(perToken?.amortized.stdDevMs).toBe(0);
  });

  it('keeps the amortised total equal to the generation span', () => {
    const result = analyzeStream(batched(), { countTokens: words });
    expect((result.perToken?.amortized.totalMs ?? 0) + result.batching.unattributedGapMs).toBe(
      result.timing.generationSpanMs,
    );
  });

  it('charges the whole frame gap to one token in the naive view and produces a bimodal shape', () => {
    const result = analyzeStream(batched(), { countTokens: words });
    // The naive series is the gaps between every frame, keepalives included.
    expect(result.naive.interToken?.count).toBe(8);
    expect(result.naive.interToken?.minMs).toBe(5);
    expect(result.naive.interToken?.maxMs).toBe(100);
    expect(result.naive.interToken?.stdDevMs).toBeGreaterThan(40);
    // The real per token series has no spread at all, because there was none.
    expect(result.perToken?.amortized.stdDevMs).toBe(0);
  });

  it('counts one token per frame in the naive view and gets the reply size wrong', () => {
    const result = analyzeStream(batched(), { countTokens: words });
    expect(result.naive.tokenCountIfOneTokenPerFrame).toBe(9);
    expect(result.tokens.outputTokens).toBe(12);
  });

  it('excludes keepalives from the observed frame gaps', () => {
    const result = analyzeStream(batched(), { countTokens: words });
    expect(result.interFrame?.count).toBe(2);
    expect(result.interFrame?.meanMs).toBe(100);
    expect(result.frames.keepalive).toBe(3);
  });

  it('marks the amortised spread as a lower bound whenever batching happened', () => {
    const result = analyzeStream(batched(), { countTokens: words });
    expect(result.perToken?.spreadIsLowerBound).toBe(true);
    expect(result.perToken?.observedTokens).toBe(0);
    expect(result.perToken?.amortizedTokens).toBe(8);
    expect(result.perToken?.unbatched).toBeNull();
  });

  it('keeps an unmodelled sample from frames that delivered exactly one token', () => {
    const log: StreamLog = {
      requestAt: 0,
      chunks: [
        { at: 100, frame: role },
        { at: 200, frame: content('one') },
        { at: 230, frame: content(' two') },
        { at: 400, frame: content(' three four five') },
        { at: 440, frame: content(' six') },
        { at: 500, frame: stop },
        { at: 510, frame: usage(6) },
      ],
    };
    const result = analyzeStream(log, { countTokens: words });
    expect(result.timeline.map((f) => f.tokens)).toEqual([1, 1, 3, 1]);
    expect(result.perToken?.observedTokens).toBe(2);
    expect(result.perToken?.unbatched?.count).toBe(2);
    expect(result.perToken?.unbatched?.minMs).toBe(30);
    expect(result.perToken?.unbatched?.maxMs).toBe(40);
    // The batched frame contributes three samples of 170 / 3, which the unbatched view never sees.
    expect(result.perToken?.amortized.count).toBe(5);
  });

  it('reports no spread warning when every frame carried exactly one token', () => {
    const log: StreamLog = {
      requestAt: 0,
      chunks: [
        { at: 100, frame: role },
        { at: 200, frame: content('one') },
        { at: 240, frame: content(' two') },
        { at: 300, frame: content(' three') },
        { at: 350, frame: stop },
        { at: 360, frame: usage(3) },
      ],
    };
    const result = analyzeStream(log, { countTokens: words });
    expect(result.perToken?.spreadIsLowerBound).toBe(false);
    expect(result.perToken?.amortizedTokens).toBe(0);
    expect(result.batching.batchedFrames).toBe(0);
    expect(result.batching.batchedTokenShare).toBe(0);
  });

  it('gives no per token figures at all when no counter was supplied', () => {
    const result = analyzeStream(batched());
    expect(result.perToken).toBeNull();
    expect(result.batching.tokensPerFrameMean).toBeNull();
    expect(result.timeline.every((f) => f.tokens === null)).toBe(true);
    expect(result.interFrame?.count).toBe(2);
  });

  it('records the gap on each token bearing frame and nothing on the first', () => {
    const result = analyzeStream(batched(), { countTokens: words });
    expect(result.timeline.map((f) => f.gapMs)).toEqual([null, 100, 100]);
    expect(result.timeline.map((f) => f.index)).toEqual([1, 3, 5]);
  });
});

describe('token boundaries cross frames', () => {
  const merging = new Map([
    ['ab', 2],
    ['abc', 1],
    ['abc d', 2],
  ]);
  const mergingCounter = (text: string): number => merging.get(text) ?? words(text);

  const mergeLog = (): StreamLog => ({
    requestAt: 0,
    chunks: [
      { at: 100, frame: role },
      { at: 600, frame: content('ab') },
      { at: 700, frame: content('c') },
      { at: 900, frame: content(' d') },
      { at: 950, frame: stop },
    ],
  });

  it('counts prefixes so the total is the count of the whole reply', () => {
    const result = analyzeStream(mergeLog(), { countTokens: mergingCounter });
    expect(result.tokens.countedByCounter).toBe(2);
    expect(result.tokens.outputTokens).toBe(2);
    expect(result.tokens.source).toBe('counter');
  });

  it('shows that counting each frame on its own would overcount', () => {
    const independentSum = mergingCounter('ab') + mergingCounter('c') + mergingCounter(' d');
    expect(independentSum).toBe(4);
    const result = analyzeStream(mergeLog(), { countTokens: mergingCounter });
    expect(result.tokens.outputTokens).toBe(2);
    expect(result.tokens.outputTokens).not.toBe(independentSum);
  });

  it('credits no token to a frame whose text was reabsorbed, and counts the merge', () => {
    const result = analyzeStream(mergeLog(), { countTokens: mergingCounter });
    expect(result.timeline.map((f) => f.tokens)).toEqual([1, 0, 1]);
    expect(result.tokens.boundaryMerges).toBe(1);
    expect(result.batching.mergedFrames).toBe(1);
  });

  it('rolls the gap of a merged frame forward onto the token that completes', () => {
    const result = analyzeStream(mergeLog(), { countTokens: mergingCounter });
    expect(result.perToken?.amortized.count).toBe(1);
    expect(result.perToken?.amortized.totalMs).toBe(300);
    expect(result.timing.generationSpanMs).toBe(300);
    expect(result.batching.unattributedGapMs).toBe(0);
  });

  it('reports a trailing gap that completed no token instead of hiding it', () => {
    const trailing = new Map([
      ['ab', 1],
      ['abc', 2],
      ['abcd', 2],
    ]);
    const log: StreamLog = {
      requestAt: 0,
      chunks: [
        { at: 100, frame: role },
        { at: 600, frame: content('ab') },
        { at: 700, frame: content('c') },
        { at: 900, frame: content('d') },
        { at: 950, frame: stop },
      ],
    };
    const result = analyzeStream(log, { countTokens: (t) => trailing.get(t) ?? words(t) });
    expect(result.timeline.map((f) => f.tokens)).toEqual([1, 1, 0]);
    expect(result.perToken?.amortized.totalMs).toBe(100);
    expect(result.batching.unattributedGapMs).toBe(200);
    expect((result.perToken?.amortized.totalMs ?? 0) + result.batching.unattributedGapMs).toBe(
      result.timing.generationSpanMs,
    );
  });

  it('refuses a counter that returns zero for a non empty prefix', () => {
    try {
      analyzeStream(batched(), { countTokens: () => 0 });
      throw new Error('should have thrown');
    } catch (error) {
      expect((error as ClockError).code).toBe('badCounter');
    }
  });

  it('refuses a counter that returns NaN rather than letting it reach the percentiles', () => {
    expect(() => analyzeStream(batched(), { countTokens: () => Number.NaN })).toThrow(/latency chart made of NaN/);
  });

  it('refuses a fractional token count', () => {
    expect(() => analyzeStream(batched(), { countTokens: () => 3.5 })).toThrow(ClockError);
  });
});

describe('usage arrives after the last content chunk', () => {
  it('finds the usage frame even though it lands after the last content frame', () => {
    const result = analyzeStream(batched(), { countTokens: words });
    expect(result.tokens.outputTokens).toBe(12);
    expect(result.tokens.source).toBe('usage');
    expect(result.tokens.reportedByUsage).toBe(12);
    expect(result.tokens.inputTokens).toBe(20);
  });

  it('shows what a span closed on the last content frame would have recorded', () => {
    const result = analyzeStream(batched(), { countTokens: words });
    expect(result.naive.usageArrivesAfterLastToken).toBe(true);
    expect(result.naive.outputTokensIfClosedOnLastContent).toBe(0);
    expect(result.naive.droppedTailMs).toBe(105);
  });

  it('keeps the tail between the last token and the end of the stream', () => {
    const result = analyzeStream(batched(), { countTokens: words });
    expect(result.timing.tailMs).toBe(105);
    expect(result.timing.generationSpanMs).toBe(200);
    expect(result.timing.streamSpanMs).toBe(905);
  });

  it('warns that the usage totals were outside a content only span', () => {
    const result = analyzeStream(batched(), { countTokens: words });
    expect(result.diagnostics.map((d) => d.code)).toContain('usageAfterLastToken');
  });

  it('sees the same problem in the Anthropic shape, where usage rides on message_delta', () => {
    const result = analyzeStream(anthropic(), { countTokens: words });
    expect(result.tokens.outputTokens).toBe(3);
    expect(result.tokens.inputTokens).toBe(55);
    expect(result.naive.usageArrivesAfterLastToken).toBe(true);
    expect(result.naive.outputTokensIfClosedOnLastContent).toBe(0);
  });

  it('does not cry wolf when usage rides on the final content frame', () => {
    const log: StreamLog = {
      requestAt: 0,
      chunks: [
        { at: 100, frame: role },
        { at: 300, frame: content('one two') },
        { at: 400, frame: { choices: [{ index: 0, delta: { content: ' three' }, finish_reason: 'stop' }], usage: { completion_tokens: 3, prompt_tokens: 4 } } },
      ],
    };
    const result = analyzeStream(log, { countTokens: words });
    expect(result.naive.usageArrivesAfterLastToken).toBe(false);
    expect(result.naive.outputTokensIfClosedOnLastContent).toBe(3);
    expect(result.diagnostics.map((d) => d.code)).not.toContain('usageAfterLastToken');
  });

  it('refuses to report zero tokens when there is neither a usage frame nor a counter', () => {
    const log: StreamLog = {
      requestAt: 0,
      chunks: [{ at: 100, frame: role }, { at: 300, frame: content('one two') }, { at: 400, frame: stop }],
    };
    try {
      analyzeStream(log);
      throw new Error('should have thrown');
    } catch (error) {
      expect((error as ClockError).code).toBe('noTokenCount');
      expect((error as ClockError).message).toMatch(/Reporting zero/);
    }
  });

  it('falls back to the counter and says so when no usage frame arrived', () => {
    const log: StreamLog = {
      requestAt: 0,
      chunks: [{ at: 100, frame: role }, { at: 300, frame: content('one two') }, { at: 400, frame: stop }],
    };
    const result = analyzeStream(log, { countTokens: words });
    expect(result.tokens.source).toBe('counter');
    expect(result.tokens.reportedByUsage).toBeNull();
    expect(result.diagnostics.map((d) => d.code)).toContain('noUsageFrame');
  });

  it('prefers the provider total but reports the disagreement', () => {
    const log: StreamLog = {
      requestAt: 0,
      chunks: [
        { at: 100, frame: role },
        { at: 300, frame: content('one two') },
        { at: 400, frame: stop },
        { at: 410, frame: usage(9) },
      ],
    };
    const result = analyzeStream(log, { countTokens: words });
    expect(result.tokens.outputTokens).toBe(9);
    expect(result.tokens.countedByCounter).toBe(2);
    const mismatch = result.diagnostics.find((d) => d.code === 'tokenCountMismatch');
    expect(mismatch?.message).toMatch(/9 output tokens but countTokens found 2/);
  });

  it('ignores the partial output count on message_start', () => {
    // message_start says output_tokens 1. Trusting it would report a three token reply as one.
    const result = analyzeStream(anthropic(), { countTokens: words });
    expect(result.tokens.reportedByUsage).toBe(3);
  });
});

describe('completion and truncation', () => {
  it('refuses a stream that never signalled completion', () => {
    const log: StreamLog = {
      requestAt: 0,
      chunks: [{ at: 100, frame: role }, { at: 300, frame: content('one two') }, { at: 400, frame: usage(2) }],
    };
    try {
      analyzeStream(log, { countTokens: words });
      throw new Error('should have thrown');
    } catch (error) {
      expect((error as ClockError).code).toBe('incompleteStream');
      expect((error as ClockError).message).toMatch(/biased high/);
    }
  });

  it('analyses a truncated stream when asked, and flags it both ways', () => {
    const log: StreamLog = {
      requestAt: 0,
      chunks: [{ at: 100, frame: role }, { at: 300, frame: content('one two') }, { at: 400, frame: usage(2) }],
    };
    const result = analyzeStream(log, { countTokens: words, allowIncomplete: true });
    expect(result.complete).toBe(false);
    expect(result.diagnostics.map((d) => d.code)).toContain('incompleteStream');
  });

  it('accepts a finish reason as the completion signal', () => {
    expect(analyzeStream(batched(), { countTokens: words }).complete).toBe(true);
  });

  it('accepts an explicit end of stream marker', () => {
    const log: StreamLog = {
      requestAt: 0,
      chunks: [
        { at: 100, frame: role },
        { at: 300, frame: content('one two') },
        { at: 400, frame: usage(2) },
        { at: 410, frame: 'data: [DONE]' },
      ],
    };
    expect(analyzeStream(log, { countTokens: words }).complete).toBe(true);
    expect(analyzeStream(log, { countTokens: words }).frames.terminal).toBe(1);
  });

  it('treats message_stop as completion', () => {
    expect(analyzeStream(anthropic(), { countTokens: words }).complete).toBe(true);
  });

  it('reports a provider error without pretending the stream was healthy', () => {
    const log: StreamLog = {
      requestAt: 0,
      chunks: [
        { at: 40, frame: { type: 'message_start', message: { usage: { input_tokens: 5 } } } },
        { at: 200, frame: { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'one two' } } },
        { at: 400, frame: { type: 'error', error: { type: 'overloaded_error', message: 'Overloaded' } } },
      ],
    };
    const result = analyzeStream(log, { countTokens: words });
    const diagnostic = result.diagnostics.find((d) => d.code === 'streamError');
    expect(diagnostic?.message).toMatch(/Overloaded/);
  });

  it('uses the recorded close time as the end of the stream when it is later than the last frame', () => {
    const log: StreamLog = { ...batched(), closedAt: 1000 };
    const result = analyzeStream(log, { countTokens: words });
    expect(result.timing.endAt).toBe(1000);
    expect(result.timing.streamSpanMs).toBe(1000);
    expect(result.timing.tailMs).toBe(200);
  });
});

describe('throughput', () => {
  it('excludes the first frame tokens from the decode rate', () => {
    const result = analyzeStream(batched(), { countTokens: words });
    // Twelve tokens, four of them delivered in the frame that ended the time to
    // first token, and a two hundred millisecond generation span.
    expect(result.tokens.decodeTokensPerSecond).toBe(40);
  });

  it('charges the whole stream, queue wait and usage tail included, to the end to end rate', () => {
    const result = analyzeStream(batched(), { countTokens: words });
    expect(result.tokens.endToEndTokensPerSecond).toBeCloseTo(12 / 0.905, 6);
    expect(result.tokens.endToEndTokensPerSecond).toBeLessThan(result.tokens.decodeTokensPerSecond ?? 0);
  });

  it('gives no decode rate for a single frame reply instead of dividing by zero', () => {
    const log: StreamLog = {
      requestAt: 0,
      chunks: [{ at: 50, frame: role }, { at: 400, frame: content('hi') }, { at: 410, frame: stop }, { at: 420, frame: usage(1) }],
    };
    const result = analyzeStream(log, { countTokens: words });
    expect(result.timing.generationSpanMs).toBe(0);
    expect(result.tokens.decodeTokensPerSecond).toBeNull();
    expect(result.perToken).toBeNull();
    expect(result.interFrame).toBeNull();
  });

  it('gives no decode rate when every token arrived in the same millisecond', () => {
    const log: StreamLog = {
      requestAt: 0,
      chunks: [
        { at: 50, frame: role },
        { at: 400, frame: content('one two') },
        { at: 400, frame: content(' three') },
        { at: 410, frame: stop },
        { at: 420, frame: usage(3) },
      ],
    };
    const result = analyzeStream(log, { countTokens: words });
    expect(result.tokens.decodeTokensPerSecond).toBeNull();
    expect(result.perToken?.amortized.meanMs).toBe(0);
  });
});

describe('diagnostics and tallies', () => {
  it('names the keepalives that landed in the middle of generation', () => {
    const result = analyzeStream(batched(), { countTokens: words });
    const diagnostic = result.diagnostics.find((d) => d.code === 'keepalivesDuringGeneration');
    expect(diagnostic?.message).toMatch(/^2 keepalive frames/);
  });

  it('warns when the recording clock cannot separate arrivals', () => {
    const log: StreamLog = {
      requestAt: 0,
      chunks: [
        { at: 100, frame: role },
        { at: 200, frame: content('a') },
        { at: 200, frame: content(' b') },
        { at: 200, frame: content(' c') },
        { at: 300, frame: content(' d') },
        { at: 300, frame: content(' e') },
        { at: 400, frame: stop },
        { at: 410, frame: usage(5) },
      ],
    };
    const result = analyzeStream(log, { countTokens: words });
    const diagnostic = result.diagnostics.find((d) => d.code === 'coarseClock');
    expect(diagnostic?.message).toMatch(/3 of 4 gaps/);
  });

  it('does not warn about a coarse clock on a short sample', () => {
    const log: StreamLog = {
      requestAt: 0,
      chunks: [
        { at: 100, frame: role },
        { at: 200, frame: content('a') },
        { at: 200, frame: content(' b') },
        { at: 400, frame: stop },
        { at: 410, frame: usage(2) },
      ],
    };
    expect(analyzeStream(log, { countTokens: words }).diagnostics.map((d) => d.code)).not.toContain('coarseClock');
  });

  it('tallies every frame kind it saw', () => {
    const result = analyzeStream(batched(), { countTokens: words });
    expect(result.frames).toMatchObject({
      total: 9,
      content: 3,
      keepalive: 3,
      prelude: 1,
      usage: 1,
      control: 1,
      terminal: 0,
      reasoning: 0,
      toolArguments: 0,
      emptyTokenFrames: 0,
    });
  });

  it('counts token bearing frames that carried no text at all', () => {
    const log: StreamLog = {
      requestAt: 0,
      chunks: [
        { at: 100, frame: role },
        { at: 200, frame: { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: '' } } },
        { at: 300, frame: content('one two') },
        { at: 400, frame: stop },
        { at: 410, frame: usage(2) },
      ],
    };
    const result = analyzeStream(log, { countTokens: words });
    expect(result.frames.emptyTokenFrames).toBe(1);
    expect(result.timing.timeToFirstTokenMs).toBe(300);
  });
});

describe('unknown providers', () => {
  it('runs on a custom protocol through an adapter', () => {
    const log: StreamLog = {
      requestAt: 0,
      chunks: [
        { at: 100, frame: { op: 'open' } },
        { at: 500, frame: { op: 'text', body: 'alpha beta' } },
        { at: 600, frame: { op: 'text', body: ' gamma' } },
        { at: 700, frame: { op: 'done', total: 3 } },
      ],
    };
    const result = analyzeStream(log, {
      countTokens: words,
      adapt: (raw) => {
        const record = raw as Record<string, unknown>;
        const base = { usage: null, finishReason: null, error: null };
        if (record['op'] === 'text') return { ...base, kind: 'content', text: String(record['body']) };
        if (record['op'] === 'done') {
          return {
            ...base,
            kind: 'usage',
            text: '',
            usage: { outputTokens: Number(record['total']), inputTokens: null },
            finishReason: 'stop',
          };
        }
        return { ...base, kind: 'prelude', text: '' };
      },
    });
    expect(result.timing.timeToFirstTokenMs).toBe(500);
    expect(result.timing.timeToFirstFrameMs).toBe(100);
    expect(result.tokens.outputTokens).toBe(3);
    expect(result.naive.usageArrivesAfterLastToken).toBe(true);
    expect(result.complete).toBe(true);
  });

  it('refuses an unknown frame rather than assuming it carried no tokens', () => {
    const log: StreamLog = {
      requestAt: 0,
      chunks: [{ at: 100, frame: role }, { at: 200, frame: { surprise: true } }, { at: 300, frame: stop }],
    };
    try {
      analyzeStream(log, { countTokens: words });
      throw new Error('should have thrown');
    } catch (error) {
      expect((error as ClockError).code).toBe('unrecognizedFrame');
    }
  });
});
