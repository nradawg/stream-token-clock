/**
 * Every refusal carries a code so callers can branch without matching on
 * prose, and a message written for whoever is staring at a latency dashboard
 * wondering why the number moved.
 *
 * The rule this module follows: a timing number that is quietly wrong is worse
 * than no number, because a wrong number gets charted, trended, and used to
 * pick a model. So anything that would require a guess throws instead.
 */
export type ClockErrorCode =
  /** The log object itself was the wrong shape. */
  | 'badLog'
  /** A timestamp was not a finite number, or landed before the request was sent. */
  | 'badTimestamp'
  /** Frame arrival times went backwards, so no duration derived from them is trustworthy. */
  | 'nonMonotonic'
  /** A frame did not match any known streaming protocol and no adapter claimed it. */
  | 'unrecognizedFrame'
  /** One chunk carried several completions at once, so gaps belong to no single sequence. */
  | 'multipleChoices'
  /** A usage payload carried a token count that was not a non negative integer. */
  | 'badUsage'
  /** The supplied countTokens function returned something that cannot be a token count. */
  | 'badCounter'
  /** The log contains no frame that carried any output text. */
  | 'noTokenBearingFrames'
  /** Neither a usage frame nor a token counter was available, so the token total is unknown. */
  | 'noTokenCount'
  /** The stream never signalled completion, so its tail is missing and its metrics are biased. */
  | 'incompleteStream';

export class ClockError extends Error {
  constructor(
    message: string,
    readonly code: ClockErrorCode,
  ) {
    super(message);
    this.name = 'ClockError';
  }
}
