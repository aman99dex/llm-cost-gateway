# LEARN: an LLM gateway from zero

Each section is one idea and climbs the same ladder: **analogy**, **plain words**, **example**,
**deeper**, **code**, **why**, **interview**. Take one section at a time.

1. What a gateway is
2. Tokens and prices
3. Small and large models
4. Embeddings
5. The router
6. Measuring a router honestly
7. Falling back
8. The circuit breaker
9. Exact cache
10. Semantic cache, and why it is dangerous
11. Streaming
12. Traces and metrics
13. Keys and tenants
14. Testing the tests
15. The project in two minutes

---

## 1. What a gateway is

**Analogy.** A hotel reception. Guests ask one desk, not the kitchen, the cleaner and the taxi company.

**Plain words.** Apps talk to one server. It talks to the model providers.

**Example.** An app changes its base URL to the gateway and keeps its OpenAI library.

**Deeper.** Keys, prices, retries and logs would otherwise be repeated in every app. The price is one more
thing that can fail, so it must be small and fast: about 0.35 ms here.

**Code.** `answer` in `server.go` is the whole path: cache, route, call, remember.

**Interview.** *"Why a gateway and not a library?"* One place for keys and cost, for every language. A
library is better for a single app.

## 2. Tokens and prices

**Analogy.** A taxi meter that counts words, with a higher rate for the way back.

**Plain words.** Models charge per *token*, a piece of a word. Output costs more than input.

**Example.** Haiku 5.5: $0.10 per million tokens in, $0.50 out. My 240 test questions cost about one cent.

**Deeper.** Failed and repeated calls cost too. A gateway that counts only the last one reports a bill that is too low.

**Code.** `price` and `attempt` in `server.go`.

**Interview.** *"How do you attribute cost?"* Per attempt, labelled with tenant and model, and summed per request.

## 3. Small and large models

**Analogy.** You do not ask the professor for the time.

**Plain words.** Small models are cheap and good at simple things. Large ones are better and cost more.

**Example.** On movie reviews: 97% against 98% right. On school maths: 58% against 100%.

**Why.** If you knew which question is simple, you could save without losing quality. That "if" is the whole project.

**Interview.** *"What is the most a router could save?"* I measured it: a perfect one would pay 34% of the bill here.

## 4. Embeddings

**Analogy.** A map on which similar sentences are neighbours.

**Plain words.** A small model turns a text into a list of numbers. Similar meaning gives similar numbers.

**Example.** Here 384 numbers per question.

**Deeper.** *Cosine similarity* compares directions: 1 means the same. It measures "about the same topic", which is not "has the same answer".

**Code.** `Embed` in `upstream.go`, `dot` in `cache.go`.

**Example of a trap.** The model here reads 256 tokens and silently drops the rest. Two long texts with the same start look identical.

**Interview.** *"What do embeddings miss?"* Order, numbers and "not". Exactly the words that change an answer.

## 5. The router

**Analogy.** A nurse at the entrance who decides who sees which doctor.

**Plain words.** It estimates how likely the small model is to be right. At 95% or more it sends the question there.

**Example.** A movie review: `small (p=0.98)`.

**Deeper.** *Logistic regression*: multiply each number of the embedding by a learned weight, add up, squeeze
the sum to between 0 and 1. It learns from questions the small model has already answered, right or wrong.

**Code.** `Pick` in `router.go` is a few lines. `eval/train_router.py` finds the weights.

**Why.** Every doubt goes to the large model. A wrong "large" costs a fraction of a cent, a wrong "small" costs an answer.

**Interview.** *"Why not let an LLM route?"* It would cost about as much as the call I want to save.

## 6. Measuring a router honestly

**Analogy.** Do not grade students on the exact questions they practised.

**Plain words.** Split the questions in 10 parts. Train on 9, test on the tenth, ten times. This is *cross-validation*.

**Example.** At 0.95: 94.6% right, against 95.8% for always large and 90.4% for a random choice of the same size.

**Deeper.** The choice of opponent decides what you learn. Against a random choice, the router wins clearly. Against
a random choice *within each kind of question* (94.5%), the win is gone. So it recognises kinds, not difficulty. *AUC* is
the chance that a random good question gets a higher score than a random bad one: 0.67 overall, close to 0.5 within kinds.

**Code.** `eval/train_router.py` prints all of it.

**Interview.** *"Did your router work?"* It beat chance, but not a fair opponent. I can show both numbers.

## 7. Falling back

**Analogy.** If the lift is broken, take the stairs. But if the surgeon is ill, do not send the receptionist.

**Plain words.** If a model fails, try the next one. Only ever a better one.

**Example.** The small model returns broken JSON. The large one is asked, and both are on the bill.

**Deeper.** Some errors are the caller's fault (status 400). Another model may still accept the request, but
the first must not be marked as broken for it.

**Code.** `call`, `weak` and `judge` in `server.go`.

**Interview.** *"Why not fall back to the small model?"* The caller could not tell. Silent bad answers are worse than errors.

## 8. The circuit breaker

**Analogy.** The fuse in your house. It cuts the line before the wall burns.

**Plain words.** After 5 failures in a row the gateway stops asking that model for 30 seconds. Then one trial call decides.

**Example.** A provider hangs. Without a breaker, each user waits 60 seconds first. With it, only the first few do.

**Deeper.** Three states: *closed* (normal), *open* (blocked), *half-open* (one trial). The subtle bug: a slow call
from before the change comes back and is counted in the new state. Each state has a number (*epoch*), and old news is ignored.

**Code.** `breaker.go`, 84 lines.

**Interview.** *"Breaker or retry?"* Retry is for one bad call, a breaker for a bad provider. Retries alone make an outage worse.

## 9. Exact cache

**Analogy.** The waiter remembers: same table, same order, same dish.

**Plain words.** The same request returns the stored answer for free.

**Example.** Two JSON requests with different spacing are the same request. Two tenants are not.

**Deeper.** The key is a hash of the tenant and the request in a fixed form. Not cached: refusals, answers cut off
by a limit, and, by default, requests with a temperature above 0, because those callers want variety.

**Code.** `newCacheKey` in `cache.go`. The oldest unused entry leaves first (*LRU*), and each has an expiry time.

**Interview.** *"What must be in the cache key?"* Everything that can change the answer, and the tenant. Forgetting the tenant is a data leak.

## 10. Semantic cache, and why it is dangerous

**Analogy.** A waiter who thinks "no nuts, please" is nearly the same as "nuts, please".

**Plain words.** It also returns stored answers for *similar* questions.

**Example.** "From Paris to Rome" and "from Rome to Paris" score 0.998 out of 1.

**Deeper.** On real question pairs, 16% of the hits at 0.95 were wrong. A stricter threshold finds almost nothing.
Comparing numbers, negations and names helps a little. It is not enough to make it a default.

**Code.** `Similar` and `keyTokens` in `cache.go`, `eval/cache_eval.py`.

**Interview.** *"Which threshold do you use?"* First ask what a wrong hit costs. Then measure on your own questions.

## 11. Streaming

**Analogy.** Reading a letter while it is still being written.

**Plain words.** The answer arrives in pieces, so the user sees something at once.

**Example.** Each piece is one line starting with `data:` (*server-sent events*). The last says `[DONE]`.

**Deeper.** Once the first piece is out, there is no way back: no other model, no error status. A broken stream
therefore ends with an error and without `[DONE]`. For streams the time limit counts silence, and thinking is not silence.

**Code.** `writer` and `attempt` in `server.go`.

**Interview.** *"What is hard about streaming through a proxy?"* Errors after the headers have left, and the bill for half an answer.

## 12. Traces and metrics

**Analogy.** A trace is one parcel's tracking page. A metric is the number of parcels per day.

**Plain words.** A trace shows the steps of one request (*spans*) with their times. A metric counts over all requests.

**Example.** One trace: embedding, small model failed, large model answered, cost.

**Deeper.** *OpenTelemetry* is the common standard, so any tool can read it. Prompts are private and stay out. A test
sends a marked prompt and searches all spans for it.

**Code.** `telemetry.go`.

**Interview.** *"Do you log prompts?"* Not by default. They contain customer data.

## 13. Keys and tenants

**Analogy.** Each guest has their own room key. Only the hotel has the master key.

**Plain words.** A *tenant* is one customer or team with its own key. The provider's key stays in the gateway.

**Deeper.** Only hashes are kept in memory. The comparison takes the same time for right and wrong keys, so nobody
can guess a key by measuring time. `gateway.json` holds the *name* of the variable with the key, never the key.

**Code.** `authenticate` in `server.go`.

**Interview.** *"What is a timing attack?"* Learning a secret from how long a check takes.

## 14. Testing the tests

**Analogy.** Set off the smoke alarm on purpose.

**Plain words.** Break the code and see whether a test fails. If none does, the test is missing. This is *mutation testing*.

**Example.** 15 breaks, 3 unnoticed at first. One was the epoch in the breaker.

**Deeper.** `go test -race` also looks for two goroutines touching the same data without a lock.

**Interview.** *"Is coverage enough?"* It says a line ran, not that anyone checked the result.

## 15. The project in two minutes

"It is a Go gateway that speaks the OpenAI API in front of several models. A small learned router sends easy
questions to a local model and the rest to Claude. If something fails it moves up to a better model, never down.
Circuit breakers, an exact cache, and a cost record for every attempt, with OpenTelemetry.

The interesting part is what I measured. The router beats chance: 95% right at 90% of the bill. But a model like
Haiku is so cheap that this saves less than a cent per thousand requests. And a fairer comparison showed that it had
learned the kind of question, not how hard it is. With a handful of known features, picking the model in code does the same.

The semantic cache was the second surprise. At a similarity of 0.95, one hit in six was a wrong answer. So it is
off unless a request asks for it.

It adds about a third of a millisecond. Cache and breakers are per process, and there are no budgets per tenant yet."
