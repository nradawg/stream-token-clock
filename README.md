# stream-token-clock

Turn a recorded log of streaming chunks into time to first token, inter token latency, and throughput, without the three mistakes that make those numbers look reasonable and be wrong.

```ts
import { analyzeStream } from 'stream-token-clock';

const result = analyzeStream(
  {
    requestAt: sendTime,   // performance.now() taken immediately before the request went out
    chunks: recorded,      // [{ at, frame }] in arrival order, frame parsed or raw SSE text
  },
  { countTokens: providerTokenizer },
);

result.timing.timeToFirstTokenMs;    // 600
result.naive.timeToFirstTokenMs;     // 500, which is what marking on the first chunk gives you
result.perToken.amortized.meanMs;    // 25
result.naive.interToken.stdDevMs;    // 45.7, jitter that never happened
result.tokens.outputTokens;          // 12, from a usage frame that landed after the last content
result.naive.outputTokensIfClosedOnLastContent;   // 0
```

Zero runtime dependencies. OpenAI style chunks and Anthropic style events are understood out of the box; anything else goes through an `adapt` function.

## Wrapping a live stream

`clockStream` wraps any async iterable of provider events (an SDK stream, or your own SSE reader), passes every event through unchanged, and stamps each one on arrival, so there is no log to build by hand.

```ts
import { clockStream } from 'stream-token-clock';

const requestAt = performance.now();                 // before the request goes out
const stream = clockStream(await client.messages.create({ ...params, stream: true }), { requestAt });

for await (const event of stream) handle(event);     // same events, same order

const result = stream.analyze({ countTokens: providerTokenizer });
result.timing.timeToFirstTokenMs;
result.tokens.decodeTokensPerSecond;
stream.log();                                        // the StreamLog, if you want to store it
```

Pass `requestAt` whenever the SDK only returns the stream after the response headers arrive; without it the mark is taken when `clockStream` is called. Anthropic Messages events, OpenAI Chat Completions chunks, and OpenAI Responses events (`response.output_text.delta`, `response.completed` and the rest) are all read directly. For Chat Completions, ask for `stream_options: { include_usage: true }` or supply `countTokens`.

## The first frame is not the first token

```ts
if (chunks.length === 1) ttft = now - requestStart;
```

The first frame off the wire is almost never a token. It is one of three things:

```
: ping
{"choices":[{"delta":{"role":"assistant","content":""},"finish_reason":null}]}
{"type":"message_start","message":{"usage":{"input_tokens":120,"output_tokens":1}}}
```

All three are emitted as soon as the request is accepted, which is before the prompt is queued and long before prefill finishes. So the reported time to first token is short by the entire queue wait, and short by exactly the amount that matters most: when the fleet is busy the queue is longest, which is also when the opener sits furthest ahead of the first real token. The metric gets quieter precisely as the system gets worse.

No synthetic stream test catches it. A fake server emits content immediately, so the opener and the first token land in the same millisecond and the bug has no room to show. It only appears against a loaded backend, where nobody is running assertions.

Here the first token mark is the first frame that carried output text. The naive figure is computed alongside it and kept, so the difference is a number rather than a suspicion:

```ts
result.timing.timeToFirstTokenMs;   // 600
result.timing.timeToFirstFrameMs;   // 500
result.timing.queueAndPreludeMs;    // 100, the part the naive mark drops
result.naive.understatementMs;      // 100
```

Reasoning deltas and tool call argument deltas count as tokens, because they are generated one at a time and they are billed. A reply that is nothing but a tool call still has a first token, and treating `delta.tool_calls` as structure rather than output means such a stream reports no first token at all.

## One frame is not one token

Transports batch. Four tokens generated 25 ms apart arrive in a single frame because a proxy flushed once. Charge that frame's gap to one token and that token gets 100 ms while the other three get nothing. Do it across a whole response and the histogram comes out with a spike near zero and a spike at four times the true spacing. That shape reads as model jitter. It is transport framing.

Keepalives make it worse: they add their own near zero gaps in the middle of generation, which is the near zero mode in the picture below.

```
naive, gaps between all frames        this module, per token
count    8                            count    8
mean     50.6 ms                      mean     25.0 ms
stdDev   45.7 ms                      stdDev    0.0 ms
min       5 ms   (the keepalives)     min      25 ms
max     100 ms   (the flushes)        max      25 ms
```

Same log. The model produced a token every 25 ms and never varied.

So each frame is resolved into the number of tokens it actually delivered, and the gap is spread across them. Spreading preserves the mean exactly. It does not preserve the spread, and pretending otherwise would replace one lie with another, so three things are reported instead of one:

- `perToken.amortized` is the modelled distribution. Its mean is exact. Its spread is a lower bound, because amortising flattens whatever really happened inside a batched frame.
- `perToken.unbatched` is built only from frames that delivered exactly one token. No model, no spreading. When batching is heavy this is the only honest view of the tail.
- `perToken.spreadIsLowerBound` says which of the two you are looking at.

`interFrame` is kept separately as the directly observed thing: gaps between arrivals of token bearing frames, keepalives and the usage chunk excluded. `batching` reports how much spreading was involved, including `batchedTokenShare`, the fraction of tokens that arrived alongside at least one other.

A frame that delivers no new token does not get to swallow its gap either. Its wait rolls forward onto the token that does complete, which is what keeps the sum of every per token sample equal to the generation span.

## The counter is required, and there is no default

`countTokens` has to come from the caller, using the same tokenizer the provider used. Without it a frame cannot be resolved into tokens, and every per token figure would be a per frame figure wearing a different label, which is the bug this module exists to avoid. So `perToken` is `null` rather than estimated, and `batching.tokensPerFrameMean` is `null` too.

Counting each frame's text on its own and summing is also wrong, and wrong in a direction that grows with how finely the provider chops the stream. Byte pair merges cross frame boundaries:

```
count("ab") + count("c")  =  2 + 1  =  3
count("abc")              =          1
```

The reply is one token. Summing per frame says three. So prefix counts are used: the counter sees `"ab"`, then `"abc"`, then `"abc d"`, which makes the final value the count of the whole reply by construction.

Prefix counts are not monotonic. Adding a character can merge two tokens into one and lower the count, so the raw difference between consecutive prefixes goes negative. The credited count is instead the running minimum taken from the end backwards, so a token is credited to the earliest frame after which the prefix count reaches that level and never drops below it again. That gives non negative per frame counts that sum exactly to the total, and the frames whose apparent token got reabsorbed are counted in `tokens.boundaryMerges`.

## The usage totals arrive after the last content chunk

This is the worst of the three, because it produces no visible anomaly.

```
{"choices":[{"delta":{"content":" done"},"finish_reason":null}]}
{"choices":[{"delta":{},"finish_reason":"stop"}]}
{"choices":[],"usage":{"completion_tokens":12,"prompt_tokens":20}}    <- after the text stopped
```

A span closed when the text stops records zero output tokens while its duration still looks perfectly ordinary. A zero token span does not read as broken. It reads as a request that returned nothing, and it will be investigated as a model problem or quietly averaged into a throughput number.

Anthropic has the same shape with different names: the final `output_tokens` rides on `message_delta`, which comes after the last `content_block_delta`. And `message_start` carries an `output_tokens` of its own that is a running partial, normally 1 or 2. Taking that one as the total reports a thousand token reply as a two token reply, so only the input side is read from it.

Every frame is scanned for usage regardless of position, and the last frame reporting an output count wins. The tail between the last token and the end of the stream is kept as its own number rather than folded into the generation span, since it is transport and accounting rather than generation. When neither a usage frame nor a counter is available the module throws instead of returning zero.

```ts
result.tokens.outputTokens;                      // 12
result.timing.generationSpanMs;                  // 200, first token to last token
result.timing.tailMs;                            // 105, last token to end of stream
result.naive.outputTokensIfClosedOnLastContent;  // 0
result.naive.usageArrivesAfterLastToken;         // true
```

## Throughput is two numbers

`decodeTokensPerSecond` divides by the generation span and excludes the tokens delivered in the first frame, because those were produced during the time to first token and charging them to the decode window inflates the rate on short replies. `endToEndTokensPerSecond` divides every token by the whole stream span, queue wait and usage tail included. On the log above they are 40 and 13.3. Reporting one of them as "tokens per second" with no qualifier is how two teams end up with different numbers for the same request.

## Refusals

The module throws rather than guess when a guess would be invisible in the output:

- An unrecognised frame. Assuming an unknown frame carried no tokens moves the first token mark and every gap after it.
- Arrival times that go backwards, which normally means the log was recorded with `Date.now` and the system clock stepped. The usual `Math.max(0, gap)` turns a clock step into a token that appeared instantly and shortens the measured stream by the size of the step.
- A stream that never signalled completion. Its tail is missing, so its throughput is biased high. Pass `allowIncomplete` to analyse it anyway and read `complete` on the result.
- A chunk carrying more than one choice, since interleaved sequences make every gap belong to an unknown one.
- A counter returning `NaN`, a fraction, or zero for a non empty string. That failure is raised where it happened rather than flowing into every percentile.

Softer problems come back as `diagnostics` instead: a token count that disagrees with the provider's, a clock too coarse to separate arrivals, keepalives inside the generation window, a usage frame outside a content only span.

## Known limitations

**Prefix counting is quadratic in the length of the reply.** The counter is called once per token bearing frame with a progressively longer string, so a thousand frame reply tokenizes roughly sixteen megabytes of text in total. This is the price of counting the whole reply instead of summing fragments. If it matters, memoize inside your counter: it always receives a prefix of the previous call.

**Amortised percentiles understate the tail.** `perToken.amortized` spreads a frame's gap evenly, so the spread it reports is a lower bound whenever `spreadIsLowerBound` is true. There is no way to recover the real spacing of tokens that shared a frame, because that information was never transmitted. Use `perToken.unbatched` when you need the tail and the sample is large enough.

**Arrival time is not generation time.** Everything here is measured at the receiver, so network transit and proxy buffering are inside every number. This module can tell you that four tokens arrived together; it cannot tell you whether the batching happened at the model, at a gateway, or in your own read loop.

**The per token counts depend on your tokenizer matching the provider's.** When a usage frame is present the total comes from the provider and any disagreement is reported as a `tokenCountMismatch` diagnostic, but the per frame attribution has no other source and still uses the counter.

**Tool call arguments are counted as the concatenation of name and argument text.** Providers add structural JSON around tool calls that never appears in a delta, so a tool heavy reply will usually count slightly low against the provider's own figure.

## Test

```bash
npm install
npm test   # 102 tests: frame classification, prefix attribution, batching, truncation, refusals
```

The suite is written so that the naive implementation fails it. Marking the first token at the first chunk breaks 50 tests, charging one token per frame breaks 8, and closing the span on the last content frame breaks 10.

## License

MIT
