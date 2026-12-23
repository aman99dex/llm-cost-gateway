# What broke

Kept while building. Go 1.27, Ollama on a laptop CPU, Claude Haiku 5.5.

## 1. The local model was over 100 times too slow
Ollama used 14 threads on a CPU with fast and slow cores. Every step then waits for the slowest core. With
`num_thread 4` it was usable. That is why `eval/ollama-setup.sh` creates its own model variants.

## 2. "Paris to Rome" got the answer for "Rome to Paris"
The check on names compared sorted lists. Both questions contain the same two names, and their similarity is
0.998. The order now counts, and a test has this pair.

## 3. Token counts were doubled
The Anthropic SDK creates its own trace span with the same token attributes as mine, so a sum over spans
counted them twice. It can also be told by an environment variable to record prompts, which this gateway
promises never to do. It is switched off, and the test for this fails without the switch.

## 4. A limit of 20 tokens gave an empty answer
Claude's thinking counts towards `max_tokens`. With a small limit, thinking used all of it. The gateway turns
thinking off below 1,024 tokens for models that allow it.

## 5. A broken stream was free
Providers send the token count at the end. A stream that breaks never gets there, and was booked at $0. It is
now estimated from the text.

## 6. Three bugs that no test would have caught
I broke the code in 15 places, one at a time. Three breaks went unnoticed: a late result from before the
breaker changed state, a large model tried twice, and caching an answer that had been cut off. The tests now
catch all 15.

## 7. The router looked good until I split the numbers
Over all questions it beat a random choice at every threshold. A review asked for a fairer opponent: random within
each kind of question. Against that, the advantage is gone. The router had learned to recognise movie reviews.

## 8. A comment claimed a number I had not measured
It said two order numbers that differ in one digit have a similarity of 0.98. Measured: 0.965. Numbers in this
repo now come from a script in `eval/` or a benchmark.

## 9. One request could crash its handler
Found in review. Go's JSON decoder accepts `"Messages"` for `"messages"`. The checks read one, the cache key the
other, which was empty: index out of range. The same trick got `n: 5` past a check. Field names that are not plain
lower case are now refused.

## 10. The semantic cache compared only the beginning
Found in review. The embedding model reads 256 tokens and drops the rest without a word. Two prompts with the same long
start had a similarity of 1.0, whatever they asked at the end. The gateway now looks at the token count that comes back.

## 11. A broken answer was cached
Found in review. A streamed answer cannot be replaced, so it skipped the check for bad JSON, and then went into the
cache for everyone after. A null `tool_calls` field also stored an empty message.

## 12. A thinking model was treated as dead
Found in review. The silence timer was reset only by visible text. A model that thought for longer than the limit was cut
off, and the breaker counted it as a failure.

## 13. Provider errors quoted the prompt
Found in review. The error text went to the caller, the log and the trace. This gateway promises not to record prompts, so
only the status code is kept.
