import { analyzeStream, type AnalyzeOptions, type ChunkRecord, type StreamAnalysis, type StreamLog } from './clock.js';

export interface ClockStreamOptions {
  /** Monotonic clock in milliseconds. Defaults to performance.now. */
  readonly now?: () => number;
  /**
   * Time the request was sent, on the same clock. Defaults to the moment
   * clockStream is called, so either call it before the request goes out or
   * pass the time you took yourself. Most SDKs hand back the stream only after
   * the response headers arrive, and a mark taken then drops the queue wait.
   */
  readonly requestAt?: number;
}

/** An async iterable that passes events through untouched and stamps each one on arrival. */
export interface ClockedStream<T> extends AsyncIterable<T> {
  /** The log recorded so far, in the shape analyzeStream takes. */
  log(): StreamLog;
  /** analyzeStream over the recorded log. Call it after the stream has been consumed. */
  analyze(options?: AnalyzeOptions): StreamAnalysis;
}

/**
 * Wrap a live stream of provider events (an SDK stream, or any async iterable
 * of parsed chunks or raw SSE event text) so it can be consumed as usual and
 * analysed afterwards. Events are yielded unchanged and in order.
 */
export function clockStream<T>(
  source: AsyncIterable<T>,
  options: ClockStreamOptions = {},
): ClockedStream<T> {
  const now = options.now ?? (() => performance.now());
  const requestAt = options.requestAt ?? now();
  const chunks: ChunkRecord[] = [];
  let closedAt: number | undefined;
  let started = false;

  const log = (): StreamLog =>
    closedAt === undefined
      ? { requestAt, chunks: chunks.slice() }
      : { requestAt, chunks: chunks.slice(), closedAt };

  return {
    log,
    analyze: (analyzeOptions) => analyzeStream(log(), analyzeOptions),
    [Symbol.asyncIterator](): AsyncIterator<T> {
      if (started) {
        throw new Error(
          'A clocked stream can be iterated once: a second pass would append the same events to the log with later timestamps.',
        );
      }
      started = true;
      return (async function* () {
        try {
          for await (const frame of source) {
            chunks.push({ at: now(), frame });
            yield frame;
          }
        } finally {
          closedAt = now();
        }
      })();
    },
  };
}
