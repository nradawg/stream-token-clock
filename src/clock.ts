import { ClockError } from './errors.js';
import {
  classifyFrame,
  isTokenBearingKind,
  type ClassifiedFrame,
  type FrameAdapter,
  type FrameKind,
} from './classify.js';
import { summarize, type Distribution } from './stats.js';

/** One frame as it was recorded off the wire. */
export interface ChunkRecord {
  /**
   * Arrival time in milliseconds, read from a monotonic source. Use
   * performance.now or process.hrtime, not Date.now: a clock step in the
   * middle of a stream produces a negative gap, and the usual Math.max(0, gap)
   * turns a wall clock jump into a token that looks instant.
   */
  readonly at: number;
  /** The frame itself: a parsed object, or the raw SSE text of one event. */
  readonly frame: unknown;
}

export interface StreamLog {
  /**
   * Time the request was written to the socket, on the same clock as the
   * chunks. Without it there is no time to first token, only time from the
   * first frame to the first token, which is a different and much smaller
   * number.
   */
  readonly requestAt: number;
  readonly chunks: readonly ChunkRecord[];
  /** Time the socket closed, if it was recorded. Must not precede the last chunk. */
  readonly closedAt?: number;
}

export interface AnalyzeOptions {
  /**
   * Counts tokens in a string, using the same tokenizer the provider used.
   * Required for anything per token: without it one frame cannot be resolved
   * into the tokens it delivered, and every per token figure would be a frame
   * figure wearing a different label.
   */
  readonly countTokens?: (text: string) => number;
  /** First refusal on every frame, for providers this module does not know. */
  readonly adapt?: FrameAdapter;
  /** Analyse a stream that never signalled completion. Off by default. */
  readonly allowIncomplete?: boolean;
  /** Count thinking deltas as generated tokens. Default true. */
  readonly includeReasoning?: boolean;
  /** Count tool call name and argument deltas as generated tokens. Default true. */
  readonly includeToolArguments?: boolean;
}

export interface Timing {
  /** requestAt to the arrival of the first frame that actually carried output text. */
  readonly timeToFirstTokenMs: number;
  /** requestAt to the arrival of the first frame of any kind. This is the naive number. */
  readonly timeToFirstFrameMs: number;
  /** First frame to first token: queue wait, prefill, and any prelude, all of which the naive number drops. */
  readonly queueAndPreludeMs: number;
  /** First token bearing frame to last token bearing frame. */
  readonly generationSpanMs: number;
  /** Last token bearing frame to the end of the stream. This is where usage lives. */
  readonly tailMs: number;
  /** requestAt to the end of the stream. */
  readonly streamSpanMs: number;
  /** Absolute end of stream on the caller's clock. */
  readonly endAt: number;
}

export interface TokenReport {
  readonly outputTokens: number;
  /** Where outputTokens came from. A usage frame is authoritative; a counter is an estimate. */
  readonly source: 'usage' | 'counter';
  readonly reportedByUsage: number | null;
  readonly countedByCounter: number | null;
  readonly inputTokens: number | null;
  /**
   * Tokens after the first frame divided by the generation span. The tokens in
   * the first frame were produced during the time to first token, so charging
   * them to the generation span inflates the decode rate on short replies.
   */
  readonly decodeTokensPerSecond: number | null;
  /** Every output token divided by the whole stream span, including queue wait and the usage tail. */
  readonly endToEndTokensPerSecond: number | null;
  /** Frames whose text folded into a token that a later prefix count reabsorbed. */
  readonly boundaryMerges: number;
}

/** One token bearing frame, with what it delivered and how long it waited. */
export interface TokenFrame {
  /** Position in the original chunk log, so a frame can be found again. */
  readonly index: number;
  readonly at: number;
  readonly kind: FrameKind;
  /** Gap from the previous token bearing frame. Null for the first, whose wait is the time to first token. */
  readonly gapMs: number | null;
  /** Tokens this frame completed. Null when no countTokens was supplied. */
  readonly tokens: number | null;
  readonly text: string;
}

export interface PerTokenReport {
  /**
   * One sample per token, made by spreading each frame's gap across the tokens
   * that frame delivered. The mean is exact. The spread is not: amortising
   * flattens whatever really happened inside a batched frame.
   */
  readonly amortized: Distribution;
  /**
   * Gaps from frames that delivered exactly one token. No model, no spreading.
   * When batching is heavy this is the only honest view of the tail.
   */
  readonly unbatched: Distribution | null;
  readonly observedTokens: number;
  readonly amortizedTokens: number;
  /** True when any token's latency was amortised, so amortized spread reads low. */
  readonly spreadIsLowerBound: boolean;
}

export interface BatchingReport {
  readonly tokenBearingFrames: number;
  readonly tokensPerFrameMean: number | null;
  readonly maxTokensInFrame: number;
  /** Frames that delivered more than one token. */
  readonly batchedFrames: number;
  /** Fraction of tokens that arrived alongside at least one other token. */
  readonly batchedTokenShare: number;
  /** Frames with text that completed no new token, because the text merged into a pending one. */
  readonly mergedFrames: number;
  /** Milliseconds at the end of the stream that completed no token and so are attributed to nothing. */
  readonly unattributedGapMs: number;
}

export interface NaiveBaseline {
  /** What marking the first token at the first received chunk yields. */
  readonly timeToFirstTokenMs: number;
  /** How far under the real figure that lands. */
  readonly understatementMs: number;
  /** Gaps between every pair of adjacent frames, one token charged per frame. */
  readonly interToken: Distribution | null;
  /** Frame count, which is what one token per frame implies the reply cost. */
  readonly tokenCountIfOneTokenPerFrame: number;
  /** Output tokens a span closed on the last content frame would record. */
  readonly outputTokensIfClosedOnLastContent: number;
  /** True when the usage totals landed after the last token bearing frame. */
  readonly usageArrivesAfterLastToken: boolean;
  /** Milliseconds of stream a span closed on the last content frame never sees. */
  readonly droppedTailMs: number;
}

export type FrameTally = Readonly<Record<FrameKind, number>> & {
  readonly total: number;
  /** Frames of a token bearing kind that carried no text at all. */
  readonly emptyTokenFrames: number;
};

export type DiagnosticCode =
  | 'noUsageFrame'
  | 'usageAfterLastToken'
  | 'tokenCountMismatch'
  | 'coarseClock'
  | 'keepalivesDuringGeneration'
  | 'streamError'
  | 'incompleteStream';

export interface Diagnostic {
  readonly code: DiagnosticCode;
  readonly message: string;
}

export interface StreamAnalysis {
  /** True when the stream signalled its own completion rather than just stopping. */
  readonly complete: boolean;
  readonly timing: Timing;
  readonly tokens: TokenReport;
  /** Gaps between arrivals of token bearing frames. Directly observed, no modelling. */
  readonly interFrame: Distribution | null;
  /** Null when no countTokens was supplied, because per token figures cannot be derived without one. */
  readonly perToken: PerTokenReport | null;
  readonly batching: BatchingReport;
  readonly naive: NaiveBaseline;
  readonly frames: FrameTally;
  /** Every token bearing frame in arrival order, with its gap and its token count. */
  readonly timeline: readonly TokenFrame[];
  readonly diagnostics: readonly Diagnostic[];
}

interface TimedFrame {
  readonly at: number;
  readonly index: number;
  readonly frame: ClassifiedFrame;
}

const EMPTY_TALLY: Record<FrameKind, number> = {
  content: 0,
  reasoning: 0,
  toolArguments: 0,
  prelude: 0,
  keepalive: 0,
  usage: 0,
  terminal: 0,
  control: 0,
};

function validateLog(log: StreamLog): void {
  if (typeof log !== 'object' || log === null) {
    throw new ClockError(
      `analyzeStream needs a log object with requestAt and chunks, but received ${typeof log}. ` +
        `Build the log while the stream is running: record the time you wrote the request, then ` +
        `record an arrival time next to every frame you read.`,
      'badLog',
    );
  }
  if (typeof log.requestAt !== 'number' || !Number.isFinite(log.requestAt)) {
    throw new ClockError(
      `requestAt was ${String(log.requestAt)}, which is not a finite number. Time to first token is ` +
        `measured from the moment the request left, so without it the only available figure is the ` +
        `gap from the first frame to the first token, which excludes the queue wait and prefill and ` +
        `is typically several times smaller. Record a timestamp immediately before sending.`,
      'badTimestamp',
    );
  }
  if (!Array.isArray(log.chunks) || log.chunks.length === 0) {
    throw new ClockError(
      `The log contained no chunks. There is nothing to time. If the request failed before any ` +
        `frame arrived, record that as an error rather than as a stream with zero latency.`,
      'badLog',
    );
  }
}

function collect(log: StreamLog, adapt: FrameAdapter | undefined): TimedFrame[] {
  const frames: TimedFrame[] = [];
  let previousAt = log.requestAt;

  for (let index = 0; index < log.chunks.length; index++) {
    const record = log.chunks[index];
    if (typeof record !== 'object' || record === null || !('at' in record)) {
      throw new ClockError(
        `Chunk ${index} was not a record with an at timestamp and a frame. Every chunk must carry ` +
          `the time it arrived, because the gaps between those times are the entire measurement.`,
        'badLog',
      );
    }
    if (typeof record.at !== 'number' || !Number.isFinite(record.at)) {
      throw new ClockError(
        `Chunk ${index} arrived at ${String(record.at)}, which is not a finite number. A single bad ` +
          `timestamp poisons the gap on both sides of it and every percentile computed from them. ` +
          `Drop the chunk or repair the recorder.`,
        'badTimestamp',
      );
    }
    if (record.at < previousAt) {
      const what = index === 0 ? 'the request send time' : `chunk ${index - 1}`;
      throw new ClockError(
        `Chunk ${index} arrived at ${record.at}, which is before ${what} at ${previousAt}. Arrival ` +
          `times must not go backwards. This normally means the log was recorded with Date.now and ` +
          `the system clock stepped mid stream. Clamping the negative gap to zero would report a ` +
          `token that appeared instantly and would shorten the measured stream by the size of the ` +
          `clock step. Re record with a monotonic clock such as performance.now.`,
        'nonMonotonic',
      );
    }
    previousAt = record.at;
    frames.push({ at: record.at, index, frame: classifyFrame(record.frame, index, adapt) });
  }
  return frames;
}

/**
 * Resolve each frame's text into a count of tokens completed by that frame.
 *
 * Tokenising each frame's text on its own and summing is wrong, and wrong in a
 * direction that grows with how finely the provider chops the stream: BPE
 * merges across frame boundaries, so " hel" and "lo" count as two tokens apart
 * and one together. This counts prefixes instead, which makes the final value
 * the count of the whole reply by construction.
 *
 * Prefix counts are not monotonic. Adding a character can merge two tokens into
 * one and lower the count. So the credited count is the running minimum taken
 * from the end backwards: a token is credited to the earliest frame after which
 * the prefix count reaches that level and never drops below it again. That
 * yields non negative per frame counts that sum exactly to the total.
 */
function attributeTokens(
  bearing: readonly TimedFrame[],
  countTokens: (text: string) => number,
): { perFrame: number[]; total: number; merges: number } {
  const cumulative: number[] = [];
  let text = '';
  for (let i = 0; i < bearing.length; i++) {
    const entry = bearing[i];
    if (entry === undefined) continue;
    text += entry.frame.text;
    const count = countTokens(text);
    if (typeof count !== 'number' || !Number.isInteger(count) || count < 1) {
      throw new ClockError(
        `countTokens returned ${String(count)} for a prefix of ${text.length} characters ending at ` +
          `frame ${entry.index}. A non empty string must count as at least one whole token. A NaN or ` +
          `a fraction here would flow into every gap and produce a latency chart made of NaN, so the ` +
          `failure is raised where it happened. Check that the tokenizer is loaded and that it is ` +
          `being called with the string rather than with an object.`,
        'badCounter',
      );
    }
    cumulative.push(count);
  }

  const n = cumulative.length;
  const floor = new Array<number>(n);
  let running = cumulative[n - 1] ?? 0;
  for (let i = n - 1; i >= 0; i--) {
    running = Math.min(cumulative[i] ?? running, running);
    floor[i] = running;
  }

  const perFrame = new Array<number>(n);
  let previous = 0;
  let merges = 0;
  for (let i = 0; i < n; i++) {
    const level = floor[i] ?? previous;
    perFrame[i] = level - previous;
    if ((cumulative[i] ?? level) > level) merges++;
    previous = level;
  }
  return { perFrame, total: cumulative[n - 1] ?? 0, merges };
}

export function analyzeStream(log: StreamLog, options: AnalyzeOptions = {}): StreamAnalysis {
  validateLog(log);
  const includeReasoning = options.includeReasoning ?? true;
  const includeToolArguments = options.includeToolArguments ?? true;

  const frames = collect(log, options.adapt);
  const lastFrame = frames[frames.length - 1];
  const firstFrame = frames[0];
  if (firstFrame === undefined || lastFrame === undefined) {
    throw new ClockError('The log contained no chunks.', 'badLog');
  }

  if (log.closedAt !== undefined) {
    if (typeof log.closedAt !== 'number' || !Number.isFinite(log.closedAt)) {
      throw new ClockError(
        `closedAt was ${String(log.closedAt)}, which is not a finite number. Leave it out rather ` +
          `than passing a placeholder, and the last frame will be used as the end of the stream.`,
        'badTimestamp',
      );
    }
    if (log.closedAt < lastFrame.at) {
      throw new ClockError(
        `closedAt is ${log.closedAt} but the last frame arrived at ${lastFrame.at}. The socket ` +
          `cannot close before the last frame it delivered. Check that both timestamps come from ` +
          `the same clock.`,
        'nonMonotonic',
      );
    }
  }

  const enabled = (kind: FrameKind): boolean => {
    if (!isTokenBearingKind(kind)) return false;
    if (kind === 'reasoning') return includeReasoning;
    if (kind === 'toolArguments') return includeToolArguments;
    return true;
  };

  const bearing = frames.filter((f) => enabled(f.frame.kind) && f.frame.text.length > 0);
  const firstToken = bearing[0];
  const lastToken = bearing[bearing.length - 1];
  if (firstToken === undefined || lastToken === undefined) {
    throw new ClockError(
      `None of the ${frames.length} frames carried output text, so the stream has no first token ` +
        `and no gaps to measure. Either the reply was genuinely empty, or the frames are in a shape ` +
        `this module does not classify as content, or reasoning and tool argument deltas were ` +
        `switched off while the reply consisted only of those. Inspect the frame kinds with ` +
        `classifyFrame before analysing.`,
      'noTokenBearingFrames',
    );
  }

  const diagnostics: Diagnostic[] = [];
  const complete = frames.some((f) => f.frame.kind === 'terminal' || f.frame.finishReason !== null);
  if (!complete) {
    if (!options.allowIncomplete) {
      throw new ClockError(
        `The stream never signalled completion: there was no terminal frame and no stop reason in ` +
          `${frames.length} frames. A truncated stream is missing its tail, so its throughput is ` +
          `biased high and its usage totals are absent, and averaging it in with complete streams ` +
          `moves the fleet number for a reason nobody will find later. Pass allowIncomplete true to ` +
          `analyse it anyway, and read complete on the result before charting it.`,
        'incompleteStream',
      );
    }
    diagnostics.push({
      code: 'incompleteStream',
      message:
        'The stream never signalled completion, so the tail is missing and throughput reads high.',
    });
  }

  const errored = frames.find((f) => f.frame.error !== null);
  if (errored) {
    diagnostics.push({
      code: 'streamError',
      message: `The provider ended the stream with an error at frame ${errored.index}: ${errored.frame.error}.`,
    });
  }

  // Scan every frame for usage, not just the tail, because providers disagree
  // about where it goes: OpenAI sends a chunk of its own after the last content
  // chunk, Anthropic attaches it to message_delta before message_stop. The last
  // frame that reports output tokens is the complete one.
  let usageFrame: TimedFrame | null = null;
  let inputTokens: number | null = null;
  for (const f of frames) {
    const usage = f.frame.usage;
    if (!usage) continue;
    if (usage.inputTokens !== null) inputTokens = usage.inputTokens;
    if (usage.outputTokens !== null) usageFrame = f;
  }
  const reportedByUsage = usageFrame?.frame.usage?.outputTokens ?? null;

  let attribution: number[] | null = null;
  let countedByCounter: number | null = null;
  let boundaryMerges = 0;
  if (options.countTokens) {
    const attributed = attributeTokens(bearing, options.countTokens);
    attribution = attributed.perFrame;
    countedByCounter = attributed.total;
    boundaryMerges = attributed.merges;
  }

  if (reportedByUsage === null && countedByCounter === null) {
    throw new ClockError(
      `The log contains no usage frame and no countTokens function was supplied, so the number of ` +
        `output tokens is unknown. Reporting zero would divide a normal looking duration by nothing ` +
        `and put a stall on the chart that never happened. Either record the usage frame, which ` +
        `arrives after the last content frame and is easy to miss if the reader stops on the last ` +
        `delta, or pass countTokens so the total can be derived from the text.`,
      'noTokenCount',
    );
  }
  if (reportedByUsage === null) {
    diagnostics.push({
      code: 'noUsageFrame',
      message:
        'No usage frame was present, so the token total came from countTokens and may not match ' +
        'what the provider billed.',
    });
  }
  if (reportedByUsage !== null && countedByCounter !== null && reportedByUsage !== countedByCounter) {
    diagnostics.push({
      code: 'tokenCountMismatch',
      message:
        `The usage frame reported ${reportedByUsage} output tokens but countTokens found ` +
        `${countedByCounter}. The total below uses the provider figure; per token gaps still use ` +
        `the counter, because it is the only per frame signal. A persistent gap means the tokenizer ` +
        `does not match the model.`,
    });
  }

  const outputTokens = reportedByUsage ?? countedByCounter ?? 0;
  const source: 'usage' | 'counter' = reportedByUsage !== null ? 'usage' : 'counter';

  const endAt = log.closedAt ?? lastFrame.at;
  const timing: Timing = {
    timeToFirstTokenMs: firstToken.at - log.requestAt,
    timeToFirstFrameMs: firstFrame.at - log.requestAt,
    queueAndPreludeMs: firstToken.at - firstFrame.at,
    generationSpanMs: lastToken.at - firstToken.at,
    tailMs: endAt - lastToken.at,
    streamSpanMs: endAt - log.requestAt,
    endAt,
  };

  // Gaps between token bearing frames only. Keepalives and the usage chunk are
  // excluded here and included in the naive baseline, which is most of the
  // difference between a flat distribution and a bimodal one.
  const frameGaps: number[] = [];
  for (let i = 1; i < bearing.length; i++) {
    const current = bearing[i];
    const previous = bearing[i - 1];
    if (current === undefined || previous === undefined) continue;
    frameGaps.push(current.at - previous.at);
  }

  const perToken = attribution
    ? buildPerToken(frameGaps, attribution)
    : { report: null, unattributedGapMs: 0 };

  const tokensInFirstFrame = attribution?.[0] ?? 1;
  const decodeTokens = outputTokens - tokensInFirstFrame;
  const tokens: TokenReport = {
    outputTokens,
    source,
    reportedByUsage,
    countedByCounter,
    inputTokens,
    decodeTokensPerSecond:
      timing.generationSpanMs > 0 && decodeTokens > 0
        ? decodeTokens / (timing.generationSpanMs / 1000)
        : null,
    endToEndTokensPerSecond:
      timing.streamSpanMs > 0 ? outputTokens / (timing.streamSpanMs / 1000) : null,
    boundaryMerges,
  };

  const batching = buildBatching(
    bearing.length,
    attribution,
    countedByCounter,
    perToken.unattributedGapMs,
  );

  const allGaps: number[] = [];
  for (let i = 1; i < frames.length; i++) {
    const current = frames[i];
    const previous = frames[i - 1];
    if (current === undefined || previous === undefined) continue;
    allGaps.push(current.at - previous.at);
  }
  const usageAfterLastToken = usageFrame !== null && usageFrame.index > lastToken.index;
  if (usageAfterLastToken) {
    diagnostics.push({
      code: 'usageAfterLastToken',
      message:
        `The usage totals arrived at frame ${usageFrame?.index}, after the last frame that carried ` +
        `text. A span closed on the last content frame records zero output tokens while its ` +
        `duration still looks ordinary.`,
    });
  }

  const naive: NaiveBaseline = {
    timeToFirstTokenMs: timing.timeToFirstFrameMs,
    understatementMs: timing.timeToFirstTokenMs - timing.timeToFirstFrameMs,
    interToken: summarize(allGaps),
    tokenCountIfOneTokenPerFrame: frames.length,
    outputTokensIfClosedOnLastContent: usageAfterLastToken ? 0 : (reportedByUsage ?? 0),
    usageArrivesAfterLastToken: usageAfterLastToken,
    droppedTailMs: endAt - lastToken.at,
  };

  const zeroGaps = frameGaps.filter((gap) => gap === 0).length;
  if (frameGaps.length >= 4 && zeroGaps / frameGaps.length >= 0.25) {
    diagnostics.push({
      code: 'coarseClock',
      message:
        `${zeroGaps} of ${frameGaps.length} gaps between token bearing frames were exactly zero. ` +
        `The recording clock is too coarse to separate these arrivals, so the low end of the ` +
        `distribution is an artefact of the timer rather than of the model.`,
    });
  }

  const keepalivesInside = frames.filter(
    (f) => f.frame.kind === 'keepalive' && f.at > firstToken.at && f.at < lastToken.at,
  ).length;
  if (keepalivesInside > 0) {
    diagnostics.push({
      code: 'keepalivesDuringGeneration',
      message:
        `${keepalivesInside} keepalive frames arrived between the first and last token. They are ` +
        `excluded from the gap series here and included in the naive baseline, which is where the ` +
        `spurious near zero mode in a frame based histogram comes from.`,
    });
  }

  const timeline: TokenFrame[] = bearing.map((f, i) => ({
    index: f.index,
    at: f.at,
    kind: f.frame.kind,
    gapMs: i === 0 ? null : (frameGaps[i - 1] ?? null),
    tokens: attribution?.[i] ?? null,
    text: f.frame.text,
  }));

  return {
    complete,
    timing,
    tokens,
    interFrame: summarize(frameGaps),
    perToken: perToken.report,
    batching,
    naive,
    frames: buildTally(frames, enabled),
    timeline,
    diagnostics,
  };
}

/**
 * Spread each gap across the tokens the frame delivered.
 *
 * A frame that delivers four tokens took the whole gap to produce all four, so
 * charging the gap to one token and nothing to the other three is what makes a
 * frame based histogram bimodal: a spike near zero for the tokens that shared a
 * frame and a spike at four times the true spacing for the ones that carried
 * the gap. Dividing preserves the mean exactly.
 *
 * A frame that completes no new token, because its text merged into a token
 * still pending, must not swallow its gap either. Its wait rolls forward onto
 * the token that does complete, which keeps the sum of all samples equal to the
 * generation span.
 */
function buildPerToken(
  gaps: readonly number[],
  attribution: readonly number[],
): { report: PerTokenReport | null; unattributedGapMs: number } {
  const amortized: number[] = [];
  const unbatched: number[] = [];
  let pending = 0;
  let observed = 0;

  for (let i = 1; i < attribution.length; i++) {
    const gap = gaps[i - 1] ?? 0;
    pending += gap;
    const count = attribution[i] ?? 0;
    if (count === 0) continue;
    const each = pending / count;
    for (let k = 0; k < count; k++) amortized.push(each);
    if (count === 1) {
      unbatched.push(each);
      observed++;
    }
    pending = 0;
  }

  const distribution = summarize(amortized);
  if (distribution === null) return { report: null, unattributedGapMs: pending };
  return {
    report: {
      amortized: distribution,
      unbatched: summarize(unbatched),
      observedTokens: observed,
      amortizedTokens: amortized.length - observed,
      spreadIsLowerBound: amortized.length > observed,
    },
    unattributedGapMs: pending,
  };
}

function buildBatching(
  tokenBearingFrames: number,
  attribution: readonly number[] | null,
  total: number | null,
  unattributedGapMs: number,
): BatchingReport {
  if (attribution === null || total === null) {
    return {
      tokenBearingFrames,
      tokensPerFrameMean: null,
      maxTokensInFrame: 0,
      batchedFrames: 0,
      batchedTokenShare: 0,
      mergedFrames: 0,
      unattributedGapMs,
    };
  }
  let max = 0;
  let batchedFrames = 0;
  let batchedTokens = 0;
  let merged = 0;
  for (const count of attribution) {
    if (count > max) max = count;
    if (count > 1) {
      batchedFrames++;
      batchedTokens += count;
    }
    if (count === 0) merged++;
  }
  return {
    tokenBearingFrames,
    tokensPerFrameMean: tokenBearingFrames > 0 ? total / tokenBearingFrames : null,
    maxTokensInFrame: max,
    batchedFrames,
    batchedTokenShare: total > 0 ? batchedTokens / total : 0,
    mergedFrames: merged,
    unattributedGapMs,
  };
}

function buildTally(
  frames: readonly TimedFrame[],
  enabled: (kind: FrameKind) => boolean,
): FrameTally {
  const counts: Record<FrameKind, number> = { ...EMPTY_TALLY };
  let emptyTokenFrames = 0;
  for (const f of frames) {
    counts[f.frame.kind] += 1;
    if (enabled(f.frame.kind) && f.frame.text.length === 0) emptyTokenFrames++;
  }
  return { ...counts, total: frames.length, emptyTokenFrames };
}
