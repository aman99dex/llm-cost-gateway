# 0003. The semantic cache is opt-in

## Context
Semantic caches are often sold as a free saving. A wrong hit is a wrong answer, given fast and with confidence.

## Decision
The default is the exact cache. `X-Gateway-Cache: semantic` turns similarity on for one request. Even then
two questions can only share an answer if everything else is identical (tenant, model, system prompt,
earlier turns, parameters) and if both contain the same numbers, negations and names in the same order.

## Evidence
At similarity 0.95, 16% of hits on Quora pairs were wrong, 12% with the extra check. At 0.99 none of 5 were,
but only 2% of duplicates were found. "From Paris to Rome" and "from Rome to Paris" score 0.998.

## Consequences
- The extra check also blocks good hits (20% found becomes 15%). At 0.97 it made no visible difference, on few hits.
- The check cannot see names in lower case, or the sign of a number.
- Texts that do not fit the embedding model are never compared. Cut off at the same place, two long prompts with the same
  start get the same vector, whatever they ask at the end.
- Useful for a fixed set of support questions, where a wrong hit is cheap. Not for anything with numbers in it.
