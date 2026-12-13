import { ClockError } from './errors.js';

/**
 * What a single frame off the wire actually was.
 *
 * The whole first token problem reduces to this question, so it gets its own
 * pass instead of being inlined into the timing loop. A stream opens with
 * frames that arrive because the connection is up, not because the model
 * produced anything: an SSE comment heartbeat, a role delta with an empty
 * content string, a message_start envelope. Those frames land as soon as the
 * request is accepted, which is before the prompt is queued and long before
 * prefill finishes. Anything that treats them as the first token is measuring
 * connection setup and calling it model latency.
 */
export type FrameKind =
  /** Visible assistant text. */
  | 'content'
  /** Reasoning or thinking text. Not visible, still billed and still generated one token at a time. */
  | 'reasoning'
  /** A fragment of a tool call name or its JSON arguments. */
  | 'toolArguments'
  /** Structural opener: role delta, message_start, content_block_start. Carries no tokens. */
  | 'prelude'
  /** A heartbeat that exists to keep proxies from closing the socket. */
  | 'keepalive'
  /** Carries token totals for the request. */
  | 'usage'
  /** An explicit end of stream marker. */
  | 'terminal'
  /** Anything else that is real protocol but carries neither tokens nor totals. */
  | 'control';

export interface FrameUsage {
  /** Tokens the provider says it generated, or null when this payload only reported input. */
  readonly outputTokens: number | null;
  readonly inputTokens: number | null;
}

export interface ClassifiedFrame {
  readonly kind: FrameKind;
  /** Output text this frame appended. Empty string for every frame that carried no tokens. */
  readonly text: string;
  readonly usage: FrameUsage | null;
  /** The provider's stop reason, when this frame reported one. */
  readonly finishReason: string | null;
  /** An error payload, when the provider ended the stream by reporting a failure. */
  readonly error: string | null;
}

/** An adapter gets first refusal on every frame. Return undefined to fall through to the built ins. */
export type FrameAdapter = (frame: unknown, index: number) => ClassifiedFrame | undefined;

const TOKEN_BEARING = new Set<FrameKind>(['content', 'reasoning', 'toolArguments']);

/** True when this kind is one that can carry generated tokens. Text may still be empty. */
export function isTokenBearingKind(kind: FrameKind): boolean {
  return TOKEN_BEARING.has(kind);
}

function make(
  kind: FrameKind,
  text = '',
  rest: Partial<Pick<ClassifiedFrame, 'usage' | 'finishReason' | 'error'>> = {},
): ClassifiedFrame {
  return {
    kind,
    text,
    usage: rest.usage ?? null,
    finishReason: rest.finishReason ?? null,
    error: rest.error ?? null,
  };
}

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function asString(value: unknown): string | null {
  return typeof value === 'string' ? value : null;
}

function preview(raw: unknown): string {
  let text: string;
  try {
    text = typeof raw === 'string' ? raw : JSON.stringify(raw);
  } catch {
    text = String(raw);
  }
  if (typeof text !== 'string') text = String(raw);
  return text.length > 160 ? `${text.slice(0, 157)}...` : text;
}

function unrecognized(raw: unknown, index: number, why: string): ClockError {
  return new ClockError(
    `Frame at index ${index} was not recognised: ${why}. The payload was ${preview(raw)}. ` +
      `Guessing whether an unknown frame carried tokens would move both the first token mark and ` +
      `every gap after it, so this module refuses instead. Pass an adapt function that maps your ` +
      `provider's frames onto a ClassifiedFrame, or drop the frame from the log before analysing it.`,
    'unrecognizedFrame',
  );
}

function readTokenCount(value: unknown, field: string, index: number): number | null {
  if (value === undefined || value === null) return null;
  if (typeof value !== 'number' || !Number.isInteger(value) || value < 0) {
    throw new ClockError(
      `The usage payload on frame ${index} reported ${field} as ${String(value)}, which is not a ` +
        `non negative integer. Token totals feed throughput directly, so accepting this would put a ` +
        `fabricated rate on a chart. Fix the recorded frame, or strip the usage payload and supply ` +
        `countTokens so the total is derived from the text instead.`,
      'badUsage',
    );
  }
  return value;
}

function readUsage(value: unknown, index: number): FrameUsage | null {
  if (!isObject(value)) return null;
  const output =
    readTokenCount(value['completion_tokens'], 'completion_tokens', index) ??
    readTokenCount(value['output_tokens'], 'output_tokens', index);
  const input =
    readTokenCount(value['prompt_tokens'], 'prompt_tokens', index) ??
    readTokenCount(value['input_tokens'], 'input_tokens', index);
  if (output === null && input === null) return null;
  return { outputTokens: output, inputTokens: input };
}

/**
 * Classify one frame. `raw` is either an already parsed object or the raw SSE
 * text of a single event, including any `data:` prefix and comment lines.
 */
export function classifyFrame(raw: unknown, index: number, adapt?: FrameAdapter): ClassifiedFrame {
  if (adapt) {
    const adapted = adapt(raw, index);
    if (adapted !== undefined) return adapted;
  }
  if (typeof raw === 'string') return classifySse(raw, index);
  if (isObject(raw)) return classifyObject(raw, raw, index);
  throw unrecognized(raw, index, `a frame must be an object or SSE text, got ${typeof raw}`);
}

function classifySse(raw: string, index: number): ClassifiedFrame {
  const dataParts: string[] = [];
  let eventName: string | null = null;
  let sawComment = false;

  for (const line of raw.split(/\r?\n/)) {
    const trimmed = line.trim();
    if (trimmed === '') continue;
    // A line starting with a colon is an SSE comment. Proxies and providers both
    // send these purely to hold the connection open, which is why they show up
    // before any generation has happened.
    if (trimmed.startsWith(':')) {
      sawComment = true;
      continue;
    }
    const colon = trimmed.indexOf(':');
    const field = colon === -1 ? trimmed : trimmed.slice(0, colon);
    const value = colon === -1 ? '' : trimmed.slice(colon + 1).trim();
    if (field === 'data') dataParts.push(value);
    else if (field === 'event') eventName = value;
  }

  const payload = dataParts.join('\n');
  if (payload === '') {
    if (eventName !== null) {
      return eventName === 'ping' || eventName === 'heartbeat' ? make('keepalive') : make('control');
    }
    if (sawComment) return make('keepalive');
    throw unrecognized(raw, index, 'the event had no data field and no comment');
  }
  if (payload === '[DONE]') return make('terminal');

  let parsed: unknown;
  try {
    parsed = JSON.parse(payload);
  } catch {
    throw unrecognized(raw, index, 'the data field was neither [DONE] nor valid JSON');
  }
  if (!isObject(parsed)) {
    throw unrecognized(raw, index, 'the data field parsed to something that is not an object');
  }
  return classifyObject(parsed, raw, index);
}

function classifyObject(
  frame: Record<string, unknown>,
  raw: unknown,
  index: number,
): ClassifiedFrame {
  if (Array.isArray(frame['choices'])) return classifyChatCompletionChunk(frame, raw, index);
  if (typeof frame['type'] === 'string') return classifyEventStream(frame, raw, index);
  if (isObject(frame['message']) || isObject(frame['content'])) {
    throw unrecognized(
      raw,
      index,
      'it looks like a complete non streaming response rather than one chunk of a stream',
    );
  }
  throw unrecognized(raw, index, 'it has neither a choices array nor a type field');
}

/** OpenAI style `chat.completion.chunk` frames, and the many providers that copy them. */
function classifyChatCompletionChunk(
  frame: Record<string, unknown>,
  raw: unknown,
  index: number,
): ClassifiedFrame {
  const choices = frame['choices'] as unknown[];
  const usage = readUsage(frame['usage'], index);

  if (choices.length === 0) {
    // This is the frame the whole third bug is about. With include_usage on, the
    // totals arrive in their own chunk after the last content chunk, carrying an
    // empty choices array. A span closed on the last content frame never sees it.
    return usage ? make('usage', '', { usage }) : make('control', '', { usage: null });
  }
  if (choices.length > 1) {
    throw new ClockError(
      `Frame at index ${index} carried ${choices.length} choices in one chunk. Inter token latency ` +
        `assumes one sequence of tokens arriving in order, and interleaved choices make every gap ` +
        `belong to an unknown sequence, which turns the distribution into noise. Split the log by ` +
        `choice index and analyse each sequence on its own, or pass an adapt function that selects ` +
        `the choice you care about.`,
      'multipleChoices',
    );
  }

  const choice = choices[0];
  if (!isObject(choice)) throw unrecognized(raw, index, 'the first choice was not an object');
  const finishReason = asString(choice['finish_reason']);
  const extras = { usage, finishReason };

  if (isObject(choice['message'])) {
    throw unrecognized(
      raw,
      index,
      'the choice carried a full message rather than a delta, so this is a non streaming response',
    );
  }

  const delta = choice['delta'];
  if (delta === undefined || delta === null) {
    return make('control', '', extras);
  }
  if (!isObject(delta)) throw unrecognized(raw, index, 'the delta was not an object');

  const content = asString(delta['content']);
  if (content !== null && content !== '') return make('content', content, extras);

  const reasoning = asString(delta['reasoning_content']) ?? asString(delta['reasoning']);
  if (reasoning !== null && reasoning !== '') return make('reasoning', reasoning, extras);

  const toolCalls = delta['tool_calls'];
  if (Array.isArray(toolCalls)) {
    let text = '';
    for (const call of toolCalls) {
      if (!isObject(call)) continue;
      const fn = call['function'];
      if (!isObject(fn)) continue;
      // The function name is generated too, so it costs output tokens. Charging
      // only the arguments understates the count on short tool calls.
      text += asString(fn['name']) ?? '';
      text += asString(fn['arguments']) ?? '';
    }
    if (text !== '') return make('toolArguments', text, extras);
    return make('prelude', '', extras);
  }

  // An empty content string alongside a role is the canonical opener. It is the
  // frame that makes naive time to first token look good.
  if (delta['role'] !== undefined || content === '') return make('prelude', '', extras);
  return make('control', '', extras);
}

/** Anthropic style typed events. */
function classifyEventStream(
  frame: Record<string, unknown>,
  raw: unknown,
  index: number,
): ClassifiedFrame {
  const type = frame['type'] as string;

  switch (type) {
    case 'ping':
      return make('keepalive');

    case 'message_start': {
      const message = frame['message'];
      const usage = isObject(message) ? readUsage(message['usage'], index) : null;
      // message_start reports output_tokens as a running partial, normally 1 or 2.
      // Taking it as the total reports a handful of tokens for a thousand token
      // reply, so only the input side is kept here.
      const inputOnly: FrameUsage | null = usage
        ? { outputTokens: null, inputTokens: usage.inputTokens }
        : null;
      return make('prelude', '', { usage: inputOnly });
    }

    case 'content_block_start': {
      const block = frame['content_block'];
      const seeded = isObject(block) ? asString(block['text']) : null;
      if (seeded !== null && seeded !== '') return make('content', seeded);
      return make('prelude');
    }

    case 'content_block_delta': {
      const delta = frame['delta'];
      if (!isObject(delta)) throw unrecognized(raw, index, 'a content_block_delta had no delta');
      const deltaType = asString(delta['type']);
      switch (deltaType) {
        case 'text_delta':
          return make('content', asString(delta['text']) ?? '');
        case 'input_json_delta':
          return make('toolArguments', asString(delta['partial_json']) ?? '');
        case 'thinking_delta':
          return make('reasoning', asString(delta['thinking']) ?? '');
        case 'signature_delta':
          // A signature is attached to the thinking block after the fact. It is
          // not generated a token at a time and must not enter the gap series.
          return make('control');
        default:
          throw unrecognized(raw, index, `unknown content_block_delta type ${String(deltaType)}`);
      }
    }

    case 'content_block_stop':
      return make('control');

    case 'message_delta': {
      const usage = readUsage(frame['usage'], index);
      const delta = frame['delta'];
      const finishReason = isObject(delta) ? asString(delta['stop_reason']) : null;
      return usage
        ? make('usage', '', { usage, finishReason })
        : make('control', '', { finishReason });
    }

    case 'message_stop':
      return make('terminal');

    case 'error': {
      const error = frame['error'];
      // Anthropic nests the message under error; the Responses API puts it at the top level.
      const message = isObject(error)
        ? (asString(error['message']) ?? 'unknown')
        : (asString(frame['message']) ?? 'unknown');
      return make('terminal', '', { error: message });
    }

    default:
      if (type.startsWith('response.')) return classifyResponsesEvent(type, frame, raw, index);
      throw unrecognized(raw, index, `unknown event type ${type}`);
  }
}

/** OpenAI Responses API stream events, which are typed like Anthropic's but named `response.*`. */
function classifyResponsesEvent(
  type: string,
  frame: Record<string, unknown>,
  raw: unknown,
  index: number,
): ClassifiedFrame {
  const delta = asString(frame['delta']) ?? '';
  switch (type) {
    case 'response.output_text.delta':
    case 'response.refusal.delta':
      return make('content', delta);
    case 'response.reasoning_text.delta':
    case 'response.reasoning_summary_text.delta':
      return make('reasoning', delta);
    case 'response.function_call_arguments.delta':
      return make('toolArguments', delta);
    case 'response.created':
    case 'response.in_progress':
    case 'response.queued':
    case 'response.output_item.added':
    case 'response.content_part.added':
      return make('prelude');
    case 'response.completed':
    case 'response.incomplete': {
      // The totals ride on the closing event, after every text delta, which is
      // the same late usage shape as the chat completions usage chunk.
      const response = frame['response'];
      const usage = isObject(response) ? readUsage(response['usage'], index) : null;
      const status = (isObject(response) ? asString(response['status']) : null) ?? type.slice(9);
      return usage
        ? make('usage', '', { usage, finishReason: status })
        : make('terminal', '', { finishReason: status });
    }
    case 'response.failed': {
      const response = frame['response'];
      const error = isObject(response) ? response['error'] : null;
      const message = isObject(error) ? (asString(error['message']) ?? 'unknown') : 'unknown';
      return make('terminal', '', { error: message });
    }
    default:
      // A `.done` event repeats text that already arrived as deltas, so it is
      // structure. An unknown `.delta` might carry tokens, and that is not guessed.
      if (type.endsWith('.delta')) {
        throw unrecognized(raw, index, `unknown Responses delta event ${type}`);
      }
      return make('control');
  }
}
