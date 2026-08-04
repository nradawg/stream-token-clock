import { describe, expect, it } from 'vitest';
import { ClockError, classifyFrame, isTokenBearingKind } from '../src/index.js';

const at = (raw: unknown) => classifyFrame(raw, 0);

describe('SSE framing', () => {
  it('treats a comment line as a keepalive', () => {
    expect(at(': ping').kind).toBe('keepalive');
    expect(at(':').kind).toBe('keepalive');
  });

  it('treats the DONE sentinel as terminal', () => {
    expect(at('data: [DONE]').kind).toBe('terminal');
    expect(at('data:[DONE]').kind).toBe('terminal');
  });

  it('treats a bare ping event with no data as a keepalive', () => {
    expect(at('event: ping').kind).toBe('keepalive');
    expect(at('event: heartbeat').kind).toBe('keepalive');
  });

  it('treats a named event with no data and no known name as control', () => {
    expect(at('event: content_block_stop').kind).toBe('control');
  });

  it('joins a data payload spread over several lines', () => {
    const raw = 'event: content_block_delta\ndata: {"type":"content_block_delta",\ndata: "delta":{"type":"text_delta","text":"hi"}}';
    const frame = at(raw);
    expect(frame.kind).toBe('content');
    expect(frame.text).toBe('hi');
  });

  it('refuses a data line that is neither DONE nor JSON', () => {
    expect(() => at('data: not json at all')).toThrow(ClockError);
    expect(() => at('data: not json at all')).toThrow(/valid JSON/);
  });

  it('refuses an event with no data field and no comment', () => {
    expect(() => at('id: 42')).toThrow(/no data field/);
  });
});

describe('OpenAI style chunks', () => {
  const chunk = (choice: unknown, extra: Record<string, unknown> = {}) => ({
    object: 'chat.completion.chunk',
    choices: [choice],
    ...extra,
  });

  it('classifies the opening role delta as a prelude carrying no text', () => {
    const frame = at(chunk({ index: 0, delta: { role: 'assistant', content: '' }, finish_reason: null }));
    expect(frame.kind).toBe('prelude');
    expect(frame.text).toBe('');
    expect(isTokenBearingKind(frame.kind)).toBe(false);
  });

  it('classifies a content delta as content', () => {
    const frame = at(chunk({ index: 0, delta: { content: 'Hello' }, finish_reason: null }));
    expect(frame.kind).toBe('content');
    expect(frame.text).toBe('Hello');
    expect(isTokenBearingKind(frame.kind)).toBe(true);
  });

  it('reads the trailing usage only chunk that carries an empty choices array', () => {
    const frame = at({ object: 'chat.completion.chunk', choices: [], usage: { completion_tokens: 41, prompt_tokens: 9 } });
    expect(frame.kind).toBe('usage');
    expect(frame.usage).toEqual({ outputTokens: 41, inputTokens: 9 });
  });

  it('treats an empty choices array with no usage as control', () => {
    expect(at({ object: 'chat.completion.chunk', choices: [] }).kind).toBe('control');
  });

  it('charges the tool call name as well as its arguments', () => {
    const frame = at(
      chunk({ index: 0, delta: { tool_calls: [{ index: 0, function: { name: 'get_weather', arguments: '{"ci' } }] } }),
    );
    expect(frame.kind).toBe('toolArguments');
    expect(frame.text).toBe('get_weather{"ci');
  });

  it('treats a tool call delta with nothing to append as a prelude', () => {
    const frame = at(chunk({ index: 0, delta: { tool_calls: [{ index: 0, id: 'call_1', type: 'function' }] } }));
    expect(frame.kind).toBe('prelude');
  });

  it('classifies reasoning deltas separately from content', () => {
    expect(at(chunk({ index: 0, delta: { reasoning_content: 'let me' } })).kind).toBe('reasoning');
    expect(at(chunk({ index: 0, delta: { reasoning: 'think' } })).kind).toBe('reasoning');
  });

  it('surfaces the finish reason on the frame that reports it', () => {
    const frame = at(chunk({ index: 0, delta: {}, finish_reason: 'stop' }));
    expect(frame.finishReason).toBe('stop');
    expect(frame.kind).toBe('control');
  });

  it('keeps a finish reason that arrives on the same frame as content', () => {
    const frame = at(chunk({ index: 0, delta: { content: '!' }, finish_reason: 'stop' }));
    expect(frame.kind).toBe('content');
    expect(frame.finishReason).toBe('stop');
  });

  it('refuses a chunk carrying several choices instead of guessing which sequence a gap belongs to', () => {
    const raw = { choices: [{ index: 0, delta: { content: 'a' } }, { index: 1, delta: { content: 'b' } }] };
    expect(() => at(raw)).toThrow(ClockError);
    try {
      at(raw);
    } catch (error) {
      expect((error as ClockError).code).toBe('multipleChoices');
    }
  });

  it('refuses a complete non streaming response', () => {
    expect(() => at({ choices: [{ index: 0, message: { role: 'assistant', content: 'hi' } }] })).toThrow(
      /non streaming/,
    );
  });

  it('refuses a delta that is not an object', () => {
    expect(() => at({ choices: [{ index: 0, delta: 'oops' }] })).toThrow(/delta was not an object/);
  });
});

describe('Anthropic style events', () => {
  it('classifies ping as a keepalive', () => {
    expect(at({ type: 'ping' }).kind).toBe('keepalive');
  });

  it('keeps input tokens from message_start but drops its partial output count', () => {
    const frame = at({
      type: 'message_start',
      message: { usage: { input_tokens: 120, output_tokens: 2 } },
    });
    expect(frame.kind).toBe('prelude');
    expect(frame.usage).toEqual({ outputTokens: null, inputTokens: 120 });
  });

  it('classifies a text delta as content', () => {
    const frame = at({ type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: ' world' } });
    expect(frame.kind).toBe('content');
    expect(frame.text).toBe(' world');
  });

  it('classifies a thinking delta as reasoning', () => {
    const frame = at({ type: 'content_block_delta', index: 0, delta: { type: 'thinking_delta', thinking: 'hmm' } });
    expect(frame.kind).toBe('reasoning');
    expect(frame.text).toBe('hmm');
  });

  it('classifies a partial json delta as tool arguments', () => {
    const frame = at({ type: 'content_block_delta', index: 0, delta: { type: 'input_json_delta', partial_json: '{"a"' } });
    expect(frame.kind).toBe('toolArguments');
    expect(frame.text).toBe('{"a"');
  });

  it('does not treat a signature delta as generated text', () => {
    const frame = at({ type: 'content_block_delta', index: 0, delta: { type: 'signature_delta', signature: 'abc' } });
    expect(frame.kind).toBe('control');
    expect(frame.text).toBe('');
  });

  it('picks up seeded text on content_block_start', () => {
    const seeded = at({ type: 'content_block_start', index: 0, content_block: { type: 'text', text: 'Sure' } });
    expect(seeded.kind).toBe('content');
    expect(seeded.text).toBe('Sure');
    const empty = at({ type: 'content_block_start', index: 0, content_block: { type: 'text', text: '' } });
    expect(empty.kind).toBe('prelude');
  });

  it('reads usage and stop reason from message_delta', () => {
    const frame = at({ type: 'message_delta', delta: { stop_reason: 'end_turn' }, usage: { output_tokens: 77 } });
    expect(frame.kind).toBe('usage');
    expect(frame.usage?.outputTokens).toBe(77);
    expect(frame.finishReason).toBe('end_turn');
  });

  it('treats message_stop as terminal', () => {
    expect(at({ type: 'message_stop' }).kind).toBe('terminal');
  });

  it('turns an error event into a terminal frame that carries the message', () => {
    const frame = at({ type: 'error', error: { type: 'overloaded_error', message: 'Overloaded' } });
    expect(frame.kind).toBe('terminal');
    expect(frame.error).toBe('Overloaded');
  });

  it('refuses an unknown event type', () => {
    expect(() => at({ type: 'quantum_delta' })).toThrow(/unknown event type quantum_delta/);
  });

  it('refuses an unknown content_block_delta type', () => {
    expect(() => at({ type: 'content_block_delta', delta: { type: 'vibes_delta' } })).toThrow(
      /unknown content_block_delta type/,
    );
  });
});

describe('refusals and escape hatches', () => {
  it('refuses a usage payload whose token count is not a non negative integer', () => {
    expect(() => at({ choices: [], usage: { completion_tokens: -3 } })).toThrow(ClockError);
    expect(() => at({ choices: [], usage: { completion_tokens: 12.5 } })).toThrow(/badUsage|non negative integer/);
    try {
      at({ choices: [], usage: { output_tokens: Number.NaN } });
    } catch (error) {
      expect((error as ClockError).code).toBe('badUsage');
    }
  });

  it('refuses an object that matches no known protocol', () => {
    expect(() => at({ hello: 'there' })).toThrow(/neither a choices array nor a type field/);
  });

  it('refuses a frame that is not an object or SSE text', () => {
    expect(() => at(42)).toThrow(/must be an object or SSE text/);
    expect(() => at(null)).toThrow(ClockError);
  });

  it('lets an adapter claim a frame before the built ins see it', () => {
    const frame = classifyFrame({ mine: 'yes', chars: 'ab' }, 0, (raw) => {
      const record = raw as Record<string, unknown>;
      if (typeof record['chars'] !== 'string') return undefined;
      return { kind: 'content', text: record['chars'], usage: null, finishReason: null, error: null };
    });
    expect(frame.kind).toBe('content');
    expect(frame.text).toBe('ab');
  });

  it('falls through to the built ins when the adapter returns undefined', () => {
    const frame = classifyFrame({ type: 'ping' }, 0, () => undefined);
    expect(frame.kind).toBe('keepalive');
  });

  it('names the frame index and shows the payload in the refusal', () => {
    expect(() => classifyFrame({ nope: true }, 7)).toThrow(/index 7/);
    expect(() => classifyFrame({ nope: true }, 7)).toThrow(/\{"nope":true\}/);
  });
});
