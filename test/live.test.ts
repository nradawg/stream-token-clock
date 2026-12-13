import { describe, expect, it } from 'vitest';
import { ClockError, analyzeStream, classifyFrame, clockStream } from '../src/index.js';

const words = (text: string): number => {
  const trimmed = text.trim();
  return trimmed === '' ? 0 : trimmed.split(/\s+/).length;
};

/** Emits each event after advancing a fake clock to its arrival time. */
function replay<T>(events: readonly (readonly [number, T])[], clock: { t: number }): AsyncIterable<T> {
  return (async function* () {
    for (const [at, event] of events) {
      clock.t = at;
      yield event;
    }
  })();
}

const anthropic: readonly (readonly [number, unknown])[] = [
  [500, { type: 'message_start', message: { usage: { input_tokens: 120, output_tokens: 1 } } }],
  [505, { type: 'content_block_start', index: 0, content_block: { type: 'text', text: '' } }],
  [510, { type: 'ping' }],
  [600, { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'one two' } }],
  [650, { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: ' three' } }],
  [700, { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: ' four' } }],
  [705, { type: 'content_block_stop', index: 0 }],
  [710, { type: 'message_delta', delta: { stop_reason: 'end_turn' }, usage: { output_tokens: 4 } }],
  [715, { type: 'message_stop' }],
];

describe('clockStream', () => {
  it('passes events through unchanged and in order', async () => {
    const clock = { t: 0 };
    const stream = clockStream(replay(anthropic, clock), { now: () => clock.t });
    const seen: unknown[] = [];
    for await (const event of stream) seen.push(event);
    expect(seen).toEqual(anthropic.map(([, event]) => event));
    expect(seen[3]).toBe(anthropic[3]![1]);
  });

  it('records arrival times and analyses an Anthropic Messages stream', async () => {
    const clock = { t: 0 };
    const stream = clockStream(replay(anthropic, clock), { now: () => clock.t });
    for await (const _ of stream) void _;
    const result = stream.analyze({ countTokens: words });
    expect(result.timing.timeToFirstTokenMs).toBe(600);
    expect(result.timing.timeToFirstFrameMs).toBe(500);
    expect(result.tokens.outputTokens).toBe(4);
    expect(result.tokens.source).toBe('usage');
    expect(result.tokens.inputTokens).toBe(120);
    expect(result.timing.generationSpanMs).toBe(100);
    expect(result.tokens.decodeTokensPerSecond).toBe(20);
    expect(stream.log().closedAt).toBe(715);
  });

  it('gives the same answer as analyzeStream over the equivalent hand built log', async () => {
    const clock = { t: 0 };
    const stream = clockStream(replay(anthropic, clock), { now: () => clock.t });
    for await (const _ of stream) void _;
    const manual = analyzeStream(
      { requestAt: 0, chunks: anthropic.map(([at, frame]) => ({ at, frame })), closedAt: 715 },
      { countTokens: words },
    );
    expect(stream.analyze({ countTokens: words })).toEqual(manual);
  });

  it('takes requestAt from the caller when the request went out before the wrap', async () => {
    const clock = { t: 400 };
    const stream = clockStream(replay(anthropic, clock), { now: () => clock.t, requestAt: 100 });
    for await (const _ of stream) void _;
    expect(stream.log().requestAt).toBe(100);
    expect(stream.analyze().timing.timeToFirstTokenMs).toBe(500);
  });

  it('defaults requestAt to the moment of wrapping', () => {
    const clock = { t: 42 };
    const stream = clockStream(replay(anthropic, clock), { now: () => clock.t });
    expect(stream.log()).toEqual({ requestAt: 42, chunks: [] });
  });

  it('refuses an early exit as incomplete unless allowed, and still records closedAt', async () => {
    const clock = { t: 0 };
    const stream = clockStream(replay(anthropic, clock), { now: () => clock.t });
    for await (const event of stream) {
      if ((event as { type: string }).type === 'content_block_delta') break;
    }
    expect(stream.log().chunks).toHaveLength(4);
    expect(stream.log().closedAt).toBe(600);
    expect(() => stream.analyze({ countTokens: words })).toThrowError(ClockError);
    expect(stream.analyze({ countTokens: words, allowIncomplete: true }).tokens.outputTokens).toBe(2);
  });

  it('refuses a second iteration', async () => {
    const clock = { t: 0 };
    const stream = clockStream(replay(anthropic, clock), { now: () => clock.t });
    for await (const _ of stream) void _;
    expect(() => stream[Symbol.asyncIterator]()).toThrowError(/iterated once/);
  });

  it('uses performance.now when no clock is given', async () => {
    const stream = clockStream(replay(anthropic, { t: 0 }));
    for await (const _ of stream) void _;
    const log = stream.log();
    expect(log.chunks).toHaveLength(anthropic.length);
    expect(log.chunks[0]!.at).toBeGreaterThanOrEqual(log.requestAt);
    expect(stream.analyze().tokens.outputTokens).toBe(4);
  });
});

describe('OpenAI Responses stream events', () => {
  const responses: readonly (readonly [number, unknown])[] = [
    [300, { type: 'response.created', response: { status: 'in_progress' } }],
    [305, { type: 'response.in_progress', response: { status: 'in_progress' } }],
    [310, { type: 'response.output_item.added', output_index: 0, item: { type: 'message' } }],
    [315, { type: 'response.content_part.added', part: { type: 'output_text', text: '' } }],
    [800, { type: 'response.output_text.delta', delta: 'one two' }],
    [850, { type: 'response.output_text.delta', delta: ' three' }],
    [855, { type: 'response.output_text.done', text: 'one two three' }],
    [860, { type: 'response.content_part.done', part: { type: 'output_text', text: 'one two three' } }],
    [865, { type: 'response.output_item.done', item: { type: 'message' } }],
    [870, { type: 'response.completed', response: { status: 'completed', usage: { input_tokens: 9, output_tokens: 3 } } }],
  ];

  it('marks the first token on the first text delta, not on response.created', async () => {
    const clock = { t: 0 };
    const stream = clockStream(replay(responses, clock), { now: () => clock.t });
    for await (const _ of stream) void _;
    const result = stream.analyze({ countTokens: words });
    expect(result.timing.timeToFirstTokenMs).toBe(800);
    expect(result.naive.timeToFirstTokenMs).toBe(300);
    expect(result.tokens.outputTokens).toBe(3);
    expect(result.tokens.inputTokens).toBe(9);
    expect(result.tokens.countedByCounter).toBe(3);
  });

  it('classifies each event kind', () => {
    const kind = (frame: unknown) => classifyFrame(frame, 0).kind;
    expect(kind({ type: 'response.created' })).toBe('prelude');
    expect(kind({ type: 'response.output_text.delta', delta: 'x' })).toBe('content');
    expect(kind({ type: 'response.refusal.delta', delta: 'x' })).toBe('content');
    expect(kind({ type: 'response.reasoning_summary_text.delta', delta: 'x' })).toBe('reasoning');
    expect(kind({ type: 'response.function_call_arguments.delta', delta: '{"a"' })).toBe('toolArguments');
    expect(kind({ type: 'response.output_text.done', text: 'x' })).toBe('control');
    expect(classifyFrame({ type: 'response.output_text.done', text: 'x' }, 0).text).toBe('');
  });

  it('reads the closing events', () => {
    expect(classifyFrame({ type: 'response.completed', response: { status: 'completed', usage: { input_tokens: 1, output_tokens: 2 } } }, 0)).toMatchObject({
      kind: 'usage',
      usage: { outputTokens: 2, inputTokens: 1 },
      finishReason: 'completed',
    });
    expect(classifyFrame({ type: 'response.incomplete', response: {} }, 0)).toMatchObject({ kind: 'terminal', finishReason: 'incomplete' });
    expect(classifyFrame({ type: 'response.failed', response: { error: { message: 'boom' } } }, 0)).toMatchObject({ kind: 'terminal', error: 'boom' });
    expect(classifyFrame({ type: 'error', message: 'rate limited' }, 0)).toMatchObject({ kind: 'terminal', error: 'rate limited' });
    expect(classifyFrame({ type: 'error', error: { message: 'overloaded' } }, 0)).toMatchObject({ kind: 'terminal', error: 'overloaded' });
  });

  it('refuses an unknown delta event rather than guessing whether it carried tokens', () => {
    expect(() => classifyFrame({ type: 'response.audio.delta', delta: 'AAAA' }, 3)).toThrowError(ClockError);
  });

  it('reads the same events from raw SSE text', () => {
    const sse = 'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"hi"}';
    expect(classifyFrame(sse, 0)).toMatchObject({ kind: 'content', text: 'hi' });
  });
});
