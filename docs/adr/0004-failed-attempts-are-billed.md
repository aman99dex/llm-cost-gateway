# 0004. Every attempt is on the bill

## Context
A request can cause several paid calls. If only the last is counted, the gateway's report looks better than
the provider's invoice, and routing looks better than it is.

## Decision
The cost of a request is the sum of all its attempts. A stream that breaks off never sends its token count,
so it is estimated from the text length and marked `gateway.usage_estimated`.

The Anthropic SDK's own retries are off, because the gateway cannot see them. Its own tracing is off too,
because it reported the same tokens a second time.

## Consequences
- If a call fails before any text or token count arrives, its cost is unknown and booked as zero.
- `gateway.cost.all_large` prices the *same* token counts at the large model's price. Another model would
  have written more or fewer tokens, so it is an estimate and named as one.
