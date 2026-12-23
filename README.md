<img src="docs/banner.svg" width="100%" alt="LLM Cost Gateway. A request is routed to a small model, the small model fails, the large model answers, and the cost is recorded.">

# LLM Cost Gateway: an OpenAI-compatible LLM gateway and model router in Go

A small Go server in front of several language models. It speaks the OpenAI chat completions API, sends
each request to the cheapest model that will probably get it right, falls back when a model fails,
caches answers, and records what every request cost.

I built it to find out how much routing and caching really save. The measured answer: less than the
usual pitch says. The [numbers](#does-routing-save-money) are below, including the ones that argue against using it.

```mermaid
flowchart LR
    A[App] -- "OpenAI API<br/>tenant key" --> C{Cached?}
    C -- yes --> A
    C -- no --> E[Embed question<br/>local model] --> R{"Router:<br/>will the small<br/>model get it right?"}
    R -- "p ≥ 0.95" --> S["small<br/>local Qwen 1.5B"]
    R -- "any doubt" --> L["large<br/>Claude Haiku"]
    S -- "error, empty,<br/>cut off, bad JSON" --> L
    S --> O[Answer + cost]
    L --> O
    O --> A
    O -.-> T[(OpenTelemetry:<br/>trace per hop,<br/>cost per tenant)]
```

| Situation | What happens |
|---|---|
| A model keeps failing | After 5 failures its circuit breaker opens for 30 s. Others answer at once |
| It says `Retry-After: 20` | Believed the first time |
| The small model gives an empty, cut-off or non-JSON answer | The large one is asked, and both calls are billed. If that fails, the weak answer comes with `X-Gateway-Warning`. Once a stream has begun, only an empty answer can be replaced |
| A large model is down | Never replaced by a small one. An error is better than a quietly worse answer |
| The caller hangs up, or sends a bad request | Does not count against the model |
| A stream breaks in the middle | The caller gets an error and no `[DONE]`. The cost is estimated, not booked as zero |
| Two tenants ask the same question | Two separate cache entries |
| The embedding model is down, or would cut the text off | Requests go to the large model |

Each row has a test in [`server_test.go`](internal/gateway/server_test.go) or [`parts_test.go`](internal/gateway/parts_test.go).

## Quick start

Needs Go 1.27, Docker, and an Anthropic API key. The scripts in `eval/` need [uv](https://docs.astral.sh/uv/).

```bash
sh eval/ollama-setup.sh                     # Ollama image plus about 1 GB of models
docker compose up -d                        # Jaeger, http://localhost:16686

export ANTHROPIC_API_KEY=...
export GATEWAY_KEYS="demo:$(openssl rand -hex 16)"
export OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=http://localhost:4318/v1/traces
go run .
```

```bash
curl -i localhost:8080/v1/chat/completions -H "Authorization: Bearer <the key after demo:>" \
  -d '{"model": "auto", "messages": [{"role": "user", "content": "Is this review positive or negative? A gorgeous, witty movie."}]}'
```

`model` is `auto`, `small` or `large`. The response headers say what was decided:

```
X-Gateway-Route: small (p=0.98)
X-Gateway-Upstream: local-qwen
X-Gateway-Cost-Usd: 0.00000000
```

The first request may say `large (no estimate)`, because the embedding model is still loading and gets one second.

`X-Gateway-Cache: off | exact | semantic` overrides the cache per request. Any OpenAI client library
works if you change its base URL and key. For streams, cost and upstream come as HTTP trailers.

The Claude adapter handles text and JSON schemas, not tools or images. With the configuration in this repo, where
Claude is the only large model, such requests get a 400 unless they ask for `small`. Add an OpenAI-compatible large
model if you need them. `temperature` and `top_p` are not sent to Claude, whose current models reject them.

## Does routing save money?

240 public questions of four kinds, answered by both models and checked by a program. The router is a
logistic regression on the question's embedding. All router rows use 10-fold cross-validation, so no
question was scored by a router that had trained on it. "Random by kind" sends the same number of questions *of each
kind* to the small model, but picks them blindly.

| Policy | Sent to small | Correct | Random | Random by kind | Haiku bill |
|---|---|---|---|---|---|
| always large (Haiku 5.5) | 0% | **95.8%** | | | 100% |
| router, p ≥ 0.95 (default) | 25% | 94.6% | 90.4% | 94.5% | 90% |
| router, p ≥ 0.85 | 46% | 91.2% | 85.9% | 90.6% | 71% |
| short prompts to small | 50% | 87.1% | 85.0% | 86.1% | 67% |
| always small (Qwen 1.5B) | 100% | 74.2% | 74.2% | 74.2% | 0% |
| perfect router (sees the answers) | 77% | 97.5% | 79.2% | 81.4% | 34% |

It is a bad deal here: **the default saves $0.0043 per 1,000 requests and gets 12 more of them wrong.** Haiku is so
cheap that there is little to save. The "bill" also ignores the electricity and hardware of the local model.

The router clearly beats a random choice, but not a random choice *by kind*. So all it learned is the **kind** of
question, not its difficulty:

| Kind | Small right | Large right | Router's AUC within the kind |
|---|---|---|---|
| sentiment | 97% | 98% | 0.68 |
| reading | 73% | 87% | 0.63 |
| science | 68% | 98% | 0.48 |
| math | 58% | 100% | 0.42 |

AUC 0.5 is a coin toss. With 60 questions per kind these values are noisy: in an earlier run with 5 more
questions, sentiment had 0.81 and reading 0.45. The prompts of each kind also end with the same sentence, which makes the
kind easier to recognise than in real traffic.

So with four kinds of traffic, `"model": "small"` in the sentiment feature's code
does the same job with no router. A learned router is worth it when the large model is expensive, the
traffic is mixed, and the caller cannot tell the kinds apart. When all examples of a kind were left out of
training, at most 5% of that kind went to the small model, so it fails in the safe direction.

The threshold was chosen on the same 240 questions, and one question is 0.4 points, so differences of a point or
two mean nothing. The small model was limited to 350 output tokens. Three maths answers hit that limit and count as wrong.

## Is a semantic cache safe?

An *exact* cache is, and it is the default. A *semantic* cache returns the answer to a similar
question. I measured how often "similar" is wrong, on 600 pairs of real Quora questions that people had
labelled as the same or not:

| Similarity at least | Duplicates found | Hits that are wrong | With number/name check: found | wrong |
|---|---|---|---|---|
| 0.90 | 39% | 29% (32 of 112) | 27% | 18% (12 of 67) |
| 0.95 | 20% | 16% (8 of 49) | 15% | 12% (4 of 34) |
| 0.97 | 12% | 8% (2 of 26) | 9% | 10% (2 of 21) |
| 0.99 | 2% | 0% (0 of 5) | 2% | 0% (0 of 4) |

These rates belong to this mix, with one third true duplicates and one candidate per question. A real cache compares with
thousands of stored questions, so expect more wrong hits. The name check only sees capitalised names: "paris to rome" and
"rome to paris" still match.

On PAWS, a set of sentence pairs built to look alike, 35% to 57% of hits were wrong at every threshold.
No setting finds many duplicates and stays safe, at least with this small embedding model. So the semantic
cache exists, but a request has to ask for it ([ADR 0003](docs/adr/0003-semantic-cache-is-opt-in.md)).

## Overhead

Go benchmarks on a laptop, with a model that answers instantly:

| | Time per request |
|---|---|
| Model directly | 0.20 ms |
| Through the gateway | 0.56 ms |
| Exact cache hit | 0.29 ms |
| Semantic lookup among 10,000 entries | +9.9 ms |

`auto` also needs one embedding call, which takes far longer than the gateway itself on a CPU.

## Observability

One trace per request, with a span for the embedding and for each model tried, using OpenTelemetry's
`gen_ai.*` names. Metrics: `gateway.cost` (per tenant and model, failed attempts included),
`gateway.cost.all_large` (an estimate of the same tokens at the large model's price), `gateway.requests`,
`gateway.attempts`. Prompts, answers and the providers' error texts, which
often quote the prompt, are never recorded, and a test checks that. Jaeger only takes traces. For metrics, set
`OTEL_EXPORTER_OTLP_ENDPOINT` to an OpenTelemetry collector.

## Limits

- Cache and breakers live in one process. Several gateways would each have their own.
- No budgets or rate limits per tenant yet. The cost is recorded, not limited.
- Prices are in `gateway.json` and have to be kept up to date by hand.
- Visible defects only: a fluent wrong answer from the small model is not noticed.
- A call that times out before the provider reports tokens is booked as free, because nobody knows the count.
- 240 questions and one pair of models. Collect answers for your own traffic before trusting `router.json`:
  `uv run eval/collect.py small`, then `large`, then `uv run eval/train_router.py`.

## Tests

```bash
go test -race ./...
uv run eval/train_router.py      # the routing tables, needs Ollama
uv run eval/cache_eval.py        # the cache table, needs Ollama
```

## Read more

[`docs/WHAT_BROKE.md`](docs/WHAT_BROKE.md) · [`docs/adr/`](docs/adr/) · [`LEARN.md`](LEARN.md), the project taught from zero

## Related projects

- [durable-agent-team](https://github.com/aman99dex/durable-agent-team): agents that survive crashes, on Temporal and LangGraph
- [trajectory-eval-gate](https://github.com/aman99dex/trajectory-eval-gate): CI checks for an agent's tool calls
- [Agentic_Memory](https://github.com/aman99dex/Agentic_Memory): long-term memory for AI agents and Claude Code

## License

[MIT](LICENSE).
