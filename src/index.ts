/**
 * stream-token-clock: derive time to first token and inter token latency from
 * a raw streaming chunk log, without the three mistakes that make those numbers
 * look plausible and be wrong.
 *
 * THE FIRST FRAME IS NOT THE FIRST TOKEN
 *
 *   if (chunks.length === 1) ttft = now - requestStart;
 *
 * The first frame off the wire is almost never a token. It is an SSE comment
 * heartbeat, or a role delta with an empty content string, or a message_start
 * envelope, and it is emitted as soon as the request is accepted: before the
 * prompt is queued, before prefill runs. So the reported time to first token is
 * short by the entire queue wait, and short by exactly the amount that matters
 * most when the fleet is busy, because that is when the queue is longest and
 * the prelude frame is furthest ahead of the first real token. Nothing catches
 * this. A synthetic stream test emits content immediately, so the prelude and
 * the first token arrive in the same millisecond and the bug has no room to
 * show. Here the first token mark is the first frame that carried output text,
 * and the naive figure is computed alongside it as timeToFirstFrameMs so the
 * difference is a number you can look at.
 *
 * ONE FRAME IS NOT ONE TOKEN
 *
 * Transports batch. Four tokens generated 30 ms apart arrive in a single frame
 * because a proxy flushed once. Charging that frame's gap to one token gives
 * that token 120 ms and gives the other three nothing, and doing it across a
 * whole response yields a histogram with a spike near zero and a spike at four
 * times the true spacing. That shape reads as model jitter. It is transport
 * framing. Keepalives make it worse by adding their own near zero gaps in the
 * middle of generation. This module resolves each frame into the number of
 * tokens it actually delivered and spreads the gap across them, reports the
 * batching factor so the reader knows how much was spread, and keeps a separate
 * distribution built only from frames that delivered exactly one token, because
 * that sample is observed rather than modelled.
 *
 * Resolving a frame into tokens needs the provider's tokenizer, so countTokens
 * is required for anything per token. There is no default. Counting each
 * frame's text on its own and summing is also wrong: token merges cross frame
 * boundaries, so " hel" plus "lo" is two tokens counted apart and one counted
 * together. Prefix counts are used instead, which makes the total the count of
 * the whole reply by construction. See attributeTokens in clock.ts.
 *
 * USAGE ARRIVES AFTER THE LAST CONTENT CHUNK
 *
 * The worst of the three, because it produces no visible anomaly. OpenAI sends
 * the totals in a chunk of its own with an empty choices array, after the last
 * content delta. A span closed when the text stops therefore records zero
 * output tokens while its duration looks perfectly normal, and a zero token
 * span does not read as broken, it reads as a request that returned nothing.
 * This module scans every frame for usage regardless of position, keeps the
 * tail between the last token and the end of the stream as its own number, and
 * refuses to return at all when neither a usage frame nor a counter is
 * available rather than reporting zero.
 */
export { ClockError, type ClockErrorCode } from './errors.js';

export {
  classifyFrame,
  isTokenBearingKind,
  type ClassifiedFrame,
  type FrameAdapter,
  type FrameKind,
  type FrameUsage,
} from './classify.js';

export { percentile, summarize, type Distribution } from './stats.js';

export {
  analyzeStream,
  type AnalyzeOptions,
  type BatchingReport,
  type ChunkRecord,
  type Diagnostic,
  type DiagnosticCode,
  type FrameTally,
  type NaiveBaseline,
  type PerTokenReport,
  type StreamAnalysis,
  type StreamLog,
  type Timing,
  type TokenFrame,
  type TokenReport,
} from './clock.js';

export { clockStream, type ClockStreamOptions, type ClockedStream } from './live.js';
