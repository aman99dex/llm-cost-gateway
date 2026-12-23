# 0002. Fall back upwards only

## Context
When a model fails, another one can answer. If the large model is down, the small one is available.

## Decision
Requests move from small to large, never from large to small. If all large models fail, the caller gets 502.

They also move up when the small model's answer has a defect that a program can see: empty, cut off, or
not JSON although JSON was asked for. Both calls are billed.
If no large model can answer, the weak answer is returned with `X-Gateway-Warning`. It is paid for, the caller can see
what is wrong with it, and it is never cached.

## Alternatives rejected
- **Any answer is better than none.** The caller cannot tell a worse answer from a good one. An error
  they can handle.

## Consequences
- Availability of the large tier needs a second large model in the configuration.
- Nothing can move once a stream has started, because half an answer is already with the caller.
