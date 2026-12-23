package gateway

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/propagation"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
)

const testKey = "0123456789abcdef"

// fake is a provider whose behaviour each test sets.
type fake struct {
	*httptest.Server
	calls atomic.Int64
	do    atomic.Pointer[http.HandlerFunc]
}

func newFake(t *testing.T, h http.HandlerFunc) *fake {
	f := &fake{}
	f.do.Store(&h)
	f.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		f.calls.Add(1)
		(*f.do.Load())(w, r)
	}))
	t.Cleanup(f.Close)
	return f
}

func says(text string) http.HandlerFunc { return finishes(text, "stop") }

func finishes(text, reason string) http.HandlerFunc {
	return func(w http.ResponseWriter, _ *http.Request) {
		fmt.Fprintf(w, `{"choices":[{"message":{"role":"assistant","content":%q},"finish_reason":%q}],"usage":{"prompt_tokens":1000,"completion_tokens":100}}`, text, reason)
	}
}

func status(code int) http.HandlerFunc {
	return func(w http.ResponseWriter, _ *http.Request) { http.Error(w, "secret provider detail", code) }
}

func gatewayFor(t *testing.T, models ...UpstreamConfig) (*Server, *httptest.Server) {
	t.Helper()
	cfg := &Config{Upstreams: models, Cache: CacheConfig{Default: "off", MaxEntries: 100, TTLSeconds: 60, Similarity: 0.95}}
	for i := range cfg.Upstreams {
		cfg.Upstreams[i].Name = fmt.Sprintf("%s-%d", cfg.Upstreams[i].Tier, i)
	}
	if err := cfg.validate(); err != nil {
		t.Fatal(err)
	}
	s, err := New(cfg, map[string]string{"team-a": testKey, "team-b": testKey + "b"})
	if err != nil {
		t.Fatal(err)
	}
	srv := httptest.NewServer(s.Handler())
	t.Cleanup(srv.Close)
	return s, srv
}

func up(f *fake, tier Tier) UpstreamConfig {
	return UpstreamConfig{Kind: "openai", BaseURL: f.URL, Model: "m", Tier: tier, InputUSD: 1, OutputUSD: 10}
}

type answer struct {
	status int
	header http.Header
	body   string
}

func (a answer) text(t *testing.T) string {
	t.Helper()
	var c struct {
		Choices []struct{ Message struct{ Content string } }
	}
	if err := json.Unmarshal([]byte(a.body), &c); err != nil || len(c.Choices) != 1 {
		t.Fatalf("status %d, body %s", a.status, a.body)
	}
	return c.Choices[0].Message.Content
}

func ask(t *testing.T, srv *httptest.Server, body string, headers ...string) answer {
	t.Helper()
	req, _ := http.NewRequest("POST", srv.URL+"/v1/chat/completions", strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer "+testKey)
	for i := 0; i < len(headers); i += 2 {
		req.Header.Set(headers[i], headers[i+1])
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	for k, v := range resp.Trailer {
		resp.Header[k] = v
	}
	return answer{resp.StatusCode, resp.Header, string(b)}
}

func q(model, question, extra string) string {
	return fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":%q}]%s}`, model, question, extra)
}

func TestFallsBackAndBillsEveryAttempt(t *testing.T) {
	small, large := newFake(t, finishes("", "stop")), newFake(t, says("good"))
	_, srv := gatewayFor(t, up(small, Small), up(large, Large))
	a := ask(t, srv, q("small", "hi", ""))
	// 1000 tokens in at $1 and 100 out at $10 per million is $0.002, and it was paid twice.
	if a.text(t) != "good" || a.header.Get("X-Gateway-Cost-USD") != "0.00400000" || a.header.Get("X-Gateway-Upstream") != "large-1" {
		t.Errorf("got %+v", a)
	}
}

func TestWeakSmallAnswersAreReplaced(t *testing.T) {
	schema := `,"response_format":{"type":"json_schema","json_schema":{"schema":{"type":"object"}}}`
	for name, c := range map[string]struct {
		answer    http.HandlerFunc
		extra     string
		wantCalls int64
	}{
		"good":                       {says("fine"), "", 0},
		"not JSON":                   {says("Sure! {}"), schema, 1},
		"cut off":                    {finishes("half", "length"), "", 1},
		"cut off as the caller asks": {finishes("half", "length"), `,"max_tokens":5`, 0},
	} {
		small, large := newFake(t, c.answer), newFake(t, says("{}"))
		_, srv := gatewayFor(t, up(small, Small), up(large, Large))
		if a := ask(t, srv, q("small", "hi", c.extra)); a.status != 200 || large.calls.Load() != c.wantCalls {
			t.Errorf("%s: status %d, %d calls to large, want %d", name, a.status, large.calls.Load(), c.wantCalls)
		}
	}
}

func TestNeverMovesDownToASmallerModel(t *testing.T) {
	small, large := newFake(t, says("confident nonsense")), newFake(t, status(500))
	_, srv := gatewayFor(t, up(small, Small), up(large, Large))
	a := ask(t, srv, q("large", "hi", ""))
	if a.status != http.StatusBadGateway || small.calls.Load() != 0 || large.calls.Load() != 1 {
		t.Errorf("status %d, %d calls to small, %d to large", a.status, small.calls.Load(), large.calls.Load())
	}
	if strings.Contains(a.body, "secret") {
		t.Error("provider errors must not reach the caller")
	}
}

func TestOpenBreakerSkipsTheBrokenUpstream(t *testing.T) {
	broken, good := newFake(t, status(500)), newFake(t, says("ok"))
	_, srv := gatewayFor(t, up(broken, Large), up(good, Large))
	for range 20 {
		if a := ask(t, srv, q("large", "hi", "")); a.text(t) != "ok" {
			t.Fatal(a)
		}
	}
	if n := broken.calls.Load(); n != 5 {
		t.Errorf("the broken upstream was called %d times, want 5", n)
	}
	resp, err := http.Get(srv.URL + "/healthz")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if b, _ := io.ReadAll(resp.Body); !strings.Contains(string(b), "large-0") {
		t.Errorf("healthz does not name the open breaker: %s", b)
	}
}

func TestBadRequestsDoNotOpenTheBreaker(t *testing.T) {
	picky := newFake(t, status(400))
	s, srv := gatewayFor(t, up(picky, Large))
	for range 10 {
		if a := ask(t, srv, q("large", "hi", "")); a.status != 400 {
			t.Fatalf("status %d", a.status)
		}
	}
	if s.models[0].breaker.Open() {
		t.Error("one caller's bad requests would lock out everyone")
	}
}

func TestCallerHangingUpDoesNotOpenTheBreaker(t *testing.T) {
	slow := newFake(t, func(_ http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		<-r.Context().Done()
	})
	s, srv := gatewayFor(t, up(slow, Large))
	for range 6 {
		ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
		req, _ := http.NewRequestWithContext(ctx, "POST", srv.URL+"/v1/chat/completions", strings.NewReader(q("large", "hi", "")))
		req.Header.Set("Authorization", "Bearer "+testKey)
		if resp, err := http.DefaultClient.Do(req); err == nil {
			resp.Body.Close()
		}
		cancel()
	}
	srv.Close() // waits for the handlers
	if slow.calls.Load() == 0 || s.models[0].breaker.Open() {
		t.Errorf("%d calls, open: %v", slow.calls.Load(), s.models[0].breaker.Open())
	}
}

func TestSilentUpstreamTimesOut(t *testing.T) {
	silent := newFake(t, func(_ http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		<-r.Context().Done()
	})
	good := newFake(t, says("ok"))
	slow := up(silent, Large)
	slow.TimeoutS = 1
	_, srv := gatewayFor(t, slow, up(good, Large))
	if a := ask(t, srv, q("large", "hi", "")); a.text(t) != "ok" {
		t.Error(a)
	}
}

func streams(finish bool, parts ...string) http.HandlerFunc {
	return func(w http.ResponseWriter, _ *http.Request) {
		for _, p := range parts {
			fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{\"content\":%q}}]}\n\n", p)
		}
		if finish {
			fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: {\"choices\":[],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":2}}\n\ndata: [DONE]\n\n")
		}
	}
}

func TestStreaming(t *testing.T) {
	broken, good := newFake(t, status(503)), newFake(t, streams(true, "Hel", "lo"))
	_, srv := gatewayFor(t, up(broken, Large), up(good, Large))
	a := ask(t, srv, q("large", "hi", `,"stream":true,"stream_options":{"include_usage":true}`), "X-Gateway-Cache", "exact")
	for _, want := range []string{`"content":"Hel"`, `"content":"lo"`, `"finish_reason":"stop"`, `"prompt_tokens":7`, "data: [DONE]"} {
		if !strings.Contains(a.body, want) {
			t.Errorf("missing %s in %s", want, a.body)
		}
	}
	// The stored stream also answers a request that does not stream.
	if b := ask(t, srv, q("large", "hi", ""), "X-Gateway-Cache", "exact"); b.text(t) != "Hello" || good.calls.Load() != 1 {
		t.Errorf("%+v after %d calls", b, good.calls.Load())
	}
}

func TestBrokenStreamIsNotPassedOffAsComplete(t *testing.T) {
	cut, other := newFake(t, streams(false, "The answer is")), newFake(t, streams(true, "x"))
	_, srv := gatewayFor(t, up(cut, Large), up(other, Large))
	a := ask(t, srv, q("large", "hi", `,"stream":true`), "X-Gateway-Cache", "exact")
	if a.header.Get("X-Gateway-Cost-USD") <= "0.00000000" { // estimated: the provider never sent a count
		t.Errorf("half an answer was booked as free: %v", a.header)
	}
	if !strings.Contains(a.body, `"error"`) || strings.Contains(a.body, "[DONE]") || other.calls.Load() != 0 {
		t.Errorf("%d calls to the other model, body %s", other.calls.Load(), a.body)
	}
	if ask(t, srv, q("large", "hi", `,"stream":true`), "X-Gateway-Cache", "exact"); cut.calls.Load() != 2 {
		t.Error("half an answer was cached")
	}
}

func TestCacheIsPerTenant(t *testing.T) {
	f := newFake(t, says("private"))
	_, srv := gatewayFor(t, up(f, Large))
	ask(t, srv, q("large", "hi", ""), "X-Gateway-Cache", "exact")
	if a := ask(t, srv, q("large", "hi", ""), "X-Gateway-Cache", "exact"); !strings.HasPrefix(a.header.Get("X-Gateway-Cache"), "exact") || a.header.Get("X-Gateway-Cost-USD") != "0" {
		t.Error("the same tenant should hit", a.header)
	}
	ask(t, srv, q("large", "hi", ""), "X-Gateway-Cache", "exact", "Authorization", "Bearer "+testKey+"b")
	if f.calls.Load() != 2 {
		t.Errorf("%d calls: team-b got team-a's answer", f.calls.Load())
	}
}

func TestRefusalsAreNotCached(t *testing.T) {
	f := newFake(t, finishes("no", "content_filter"))
	_, srv := gatewayFor(t, up(f, Large))
	for range 2 {
		ask(t, srv, q("large", "hi", ""), "X-Gateway-Cache", "exact")
	}
	if f.calls.Load() != 2 {
		t.Error("a refusal was served from the cache")
	}
}

// embedderFor places every text at an angle, so that tests choose the similarity.
func embedderFor(t *testing.T, s *Server, angles map[string]float64) *fake {
	f := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		var in struct{ Input string }
		_ = json.NewDecoder(r.Body).Decode(&in)
		sin, cos := math.Sincos(angles[in.Input])
		fmt.Fprintf(w, `{"data":[{"embedding":[%f,%f]}],"usage":{"prompt_tokens":%d}}`, cos, sin, min(8, 1+len(in.Input)/20))
	})
	s.embedder = NewEmbedder(&EmbedderConfig{BaseURL: f.URL, TimeoutMS: 2000, MaxTokens: 8}, http.DefaultClient)
	return f
}

func TestSemanticCache(t *testing.T) {
	f := newFake(t, says("reset it in settings"))
	s, srv := gatewayFor(t, up(f, Large))
	embedderFor(t, s, map[string]float64{"reset password": 0, "how to reset password": 0.1, "delete account": 1, "reset password 2": 0.01})
	get := func(question string) string {
		return ask(t, srv, q("large", question, ""), "X-Gateway-Cache", "semantic").header.Get("X-Gateway-Cache")
	}
	for _, c := range []struct{ question, want string }{
		{"reset password", ""}, {"how to reset password", "semantic (0.995)"}, {"delete account", ""},
		{"reset password 2", ""}, // nearly the same vector, but a different number
	} {
		if got := get(c.question); got != c.want {
			t.Errorf("%s: cache %q, want %q", c.question, got, c.want)
		}
	}
}

func TestAutoRouting(t *testing.T) {
	small, large := newFake(t, says("s")), newFake(t, says("l"))
	s, srv := gatewayFor(t, up(small, Small), up(large, Large))
	embedder := embedderFor(t, s, map[string]float64{"easy": 0, "hard": math.Pi})
	s.router = &Router{Weights: []float32{5, 0}, Threshold: 0.9}
	for question, want := range map[string]string{"easy": "s", "hard": "l"} {
		if a := ask(t, srv, q("auto", question, "")); a.text(t) != want {
			t.Errorf("%s went to %s (%s)", question, a.text(t), a.header.Get("X-Gateway-Route"))
		}
	}
	if a := ask(t, srv, q("auto", "easy", `,"tools":[{}]`)); a.text(t) != "l" {
		t.Error("tools should go to the large model")
	}
	embedder.Close()
	if a := ask(t, srv, q("auto", "easy", "")); a.text(t) != "l" {
		t.Error("without an embedder every request should go to the large model")
	}
}

func TestRejects(t *testing.T) {
	f := newFake(t, says("x"))
	_, srv := gatewayFor(t, up(f, Large))
	for _, c := range []struct {
		body   string
		header []string
		want   int
	}{
		{q("large", "hi", ""), []string{"Authorization", "Bearer wrong"}, 401},
		{q("large", "hi", ""), []string{"Authorization", testKey}, 401},
		{q("gpt-4", "hi", ""), nil, 400},
		{q("large", "hi", `,"n":2`), nil, 400},
		{q("large", "hi", `,"n":2,"N":1`), nil, 400},
		{`{"model":"large","messages":[],"Messages":[{"role":"user","content":"hi"}]}`, nil, 400},
		{`{"model":"large","messages":null,"meſſages":[{"role":"user","content":"hi"}]}`, nil, 400},
		{`{"model":"large","messages":[]}`, nil, 400},
		{`{`, nil, 400},
		{q("large", strings.Repeat("a", maxBody), ""), nil, 413},
		{q("large", "hi", ""), []string{"X-Gateway-Cache", "yes"}, 400},
	} {
		if a := ask(t, srv, c.body, c.header...); a.status != c.want {
			t.Errorf("%.60s %v: status %d, want %d", c.body, c.header, a.status, c.want)
		}
	}
	if f.calls.Load() != 0 {
		t.Error("a rejected request reached the model")
	}
}

func TestClaudeTranslation(t *testing.T) {
	var got map[string]any
	f := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		got = nil
		_ = json.NewDecoder(r.Body).Decode(&got)
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, `{"id":"1","type":"message","role":"assistant","model":"c","content":[{"type":"thinking","thinking":"","signature":"x"},{"type":"text","text":"hey"}],"stop_reason":"end_turn","usage":{"input_tokens":10,"output_tokens":5}}`)
	})
	t.Setenv("ANTHROPIC_API_KEY", "unused")
	_, srv := gatewayFor(t, UpstreamConfig{Kind: "anthropic", BaseURL: f.URL, Model: "c", Tier: Large, Effort: "low", NoThinking: true})
	a := ask(t, srv, `{"model":"large","max_tokens":20,"temperature":0,"stop":"END","messages":[{"role":"system","content":"be brief"},{"role":"user","content":[{"type":"text","text":"hi"}]}]}`)
	if a.text(t) != "hey" {
		t.Fatal(a)
	}
	b, _ := json.Marshal(got)
	for _, want := range []string{`"system":[{"text":"be brief"`, `"max_tokens":20`, `"stop_sequences":["END"]`, `"effort":"low"`, `"thinking":{"type":"disabled"}`} {
		if !strings.Contains(string(b), want) {
			t.Errorf("missing %s in %s", want, b)
		}
	}
	if a := ask(t, srv, q("large", "hi", `,"tools":[{}]`)); a.status != 400 || !strings.Contains(a.body, "tools") {
		t.Errorf("tools should be refused with a reason, got %+v", a)
	}
}

func TestProviderErrorTextStaysInside(t *testing.T) {
	f := newFake(t, status(400))
	_, srv := gatewayFor(t, up(f, Large))
	if a := ask(t, srv, q("large", "hi", "")); a.status != 400 || strings.Contains(a.body, "secret") {
		t.Errorf("%+v", a)
	}
}

func TestRetryAfterIsHonoured(t *testing.T) {
	f := newFake(t, func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Retry-After", "20")
		w.WriteHeader(429)
	})
	_, srv := gatewayFor(t, up(f, Large))
	ask(t, srv, q("large", "hi", ""))
	if ask(t, srv, q("large", "hi", "")); f.calls.Load() != 1 {
		t.Errorf("%d calls, the provider asked us to wait after the first", f.calls.Load())
	}
}

func TestTemperatureAsksForVariety(t *testing.T) {
	f := newFake(t, says("x"))
	s, srv := gatewayFor(t, up(f, Large))
	s.cfg.Cache.Default = "exact"
	for _, c := range []struct {
		temperature string
		calls       int64
	}{{"0", 1}, {"0", 1}, {"0.7", 2}, {"0.7", 3}} {
		if ask(t, srv, q("large", "hi", `,"temperature":`+c.temperature)); f.calls.Load() != c.calls {
			t.Errorf("temperature %s: %d calls, want %d", c.temperature, f.calls.Load(), c.calls)
		}
	}
}

func TestWeakAnswerIsKeptWhenNothingBetterComes(t *testing.T) {
	small, large := newFake(t, finishes("half an ans", "length")), newFake(t, status(500))
	_, srv := gatewayFor(t, up(small, Small), up(large, Large))
	a := ask(t, srv, q("small", "hi", ""), "X-Gateway-Cache", "exact")
	if a.text(t) != "half an ans" || a.header.Get("X-Gateway-Warning") != "answer was cut off" {
		t.Errorf("%+v", a)
	}
	good := says("whole answer")
	large.do.Store(&good)
	if a := ask(t, srv, q("small", "hi", ""), "X-Gateway-Cache", "exact"); a.text(t) != "whole answer" || a.header.Get("X-Gateway-Warning") != "" {
		t.Errorf("%+v", a)
	}
}

func TestStreamedAnswerThatIsNotJSONIsNotCached(t *testing.T) {
	small := newFake(t, streams(true, "not json"))
	_, srv := gatewayFor(t, up(small, Small))
	for range 2 {
		ask(t, srv, q("small", "hi", `,"stream":true,"response_format":{"type":"json_object"}`), "X-Gateway-Cache", "exact")
	}
	if small.calls.Load() != 2 {
		t.Error("a broken answer was cached")
	}
}

func TestNullToolCallsAreNotToolCalls(t *testing.T) {
	f := newFake(t, func(w http.ResponseWriter, _ *http.Request) {
		fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"hello\",\"tool_calls\":null},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
	})
	_, srv := gatewayFor(t, up(f, Large))
	ask(t, srv, q("large", "hi", `,"stream":true`), "X-Gateway-Cache", "exact")
	if a := ask(t, srv, q("large", "hi", ""), "X-Gateway-Cache", "exact"); a.text(t) != "hello" {
		t.Error(a)
	}
}

func TestSilentThinkingIsNotSilence(t *testing.T) {
	f := newFake(t, func(w http.ResponseWriter, _ *http.Request) {
		for range 5 {
			fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"reasoning\":\"hm\"}}]}\n\n")
			_ = http.NewResponseController(w).Flush()
			time.Sleep(300 * time.Millisecond)
		}
		fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"42\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
	})
	c := up(f, Large)
	c.TimeoutS = 1 // shorter than the 1.5 s of thinking
	_, srv := gatewayFor(t, c)
	if a := ask(t, srv, q("large", "hi", `,"stream":true`)); !strings.Contains(a.body, `"content":"42"`) {
		t.Errorf("%+v", a)
	}
}

func TestTextsTheEmbedderWouldCutAreNotCompared(t *testing.T) {
	f := newFake(t, says("x"))
	s, srv := gatewayFor(t, up(f, Small), up(f, Large))
	embedderFor(t, s, nil) // every text gets the same vector
	s.router = &Router{Weights: []float32{5, 0}, Threshold: 0.9}
	long := strings.Repeat("same long start ", 20)
	for _, end := range []string{"first question", "second question"} {
		a := ask(t, srv, q("auto", long+end, ""), "X-Gateway-Cache", "semantic")
		if a.header.Get("X-Gateway-Cache") != "" || a.header.Get("X-Gateway-Route") != "large (no estimate)" {
			t.Errorf("%s: %v", end, a.header)
		}
	}
}

func TestEveryHopIsTracedWithoutPrompts(t *testing.T) {
	spans := tracetest.NewSpanRecorder()
	otel.SetTracerProvider(sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(spans)))
	otel.SetTextMapPropagator(propagation.TraceContext{})
	var traceparent string
	broken := newFake(t, status(500))
	good := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		traceparent = r.Header.Get("Traceparent")
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, `{"type":"message","role":"assistant","content":[{"type":"text","text":"answer-text"}],"stop_reason":"end_turn","usage":{"input_tokens":10,"output_tokens":5}}`)
	})
	t.Setenv("ANTHROPIC_API_KEY", "unused")
	t.Setenv("ANTHROPIC_OPEN_TELEMETRY_TRACES_CONTENT_MODE", "content")
	_, srv := gatewayFor(t, up(broken, Large), UpstreamConfig{Kind: "anthropic", BaseURL: good.URL, Model: "m", Tier: Large})
	if a := ask(t, srv, q("large", "prompt-text", "")); a.text(t) != "answer-text" {
		t.Fatal(a)
	}
	srv.Close()

	names, traces, tokens := map[string]int{}, map[string]bool{}, int64(0)
	for _, s := range spans.Ended() {
		names[s.Name()]++
		for _, a := range s.Attributes() {
			if a.Key == "gen_ai.usage.input_tokens" {
				tokens += a.Value.AsInt64()
			}
		}
		traces[s.SpanContext().TraceID().String()] = true
		if all := fmt.Sprint(s.Attributes(), s.Events(), s.Status()); strings.Contains(all, "prompt-text") || strings.Contains(all, "answer-text") {
			t.Errorf("span %s contains the conversation: %s", s.Name(), all)
		}
	}
	if len(traces) != 1 || names["chat m"] != 2 || names["POST /v1/chat/completions"] != 1 {
		t.Errorf("%d traces, spans %v", len(traces), names)
	}
	if tokens != 10 {
		t.Errorf("the spans add up to %d input tokens, but 10 were used", tokens)
	}
	for id := range traces {
		if !strings.Contains(traceparent, id) {
			t.Errorf("the model got traceparent %q, not trace %s", traceparent, id)
		}
	}
}

// The gateway's own time per request, with a model that answers at once.
func BenchmarkOverhead(b *testing.B) {
	model := httptest.NewServer(says("ok"))
	defer model.Close()
	cfg := &Config{Cache: CacheConfig{Default: "off", MaxEntries: 100, TTLSeconds: 60, Similarity: 0.95},
		Upstreams: []UpstreamConfig{{Name: "m", Kind: "openai", BaseURL: model.URL, Model: "m", Tier: Large, TimeoutS: 60}}}
	s, err := New(cfg, map[string]string{"a": testKey})
	if err != nil {
		b.Fatal(err)
	}
	srv := httptest.NewServer(s.Handler())
	defer srv.Close()
	for _, c := range []struct{ name, url, cache string }{
		{"model directly", model.URL, "off"}, {"through gateway", srv.URL + "/v1/chat/completions", "off"}, {"cache hit", srv.URL + "/v1/chat/completions", "exact"},
	} {
		b.Run(c.name, func(b *testing.B) {
			for b.Loop() {
				req, _ := http.NewRequest("POST", c.url, strings.NewReader(q("large", "hi", "")))
				req.Header.Set("Authorization", "Bearer "+testKey)
				req.Header.Set("X-Gateway-Cache", c.cache)
				resp, err := http.DefaultClient.Do(req)
				if err != nil {
					b.Fatal(err)
				}
				_, _ = io.Copy(io.Discard, resp.Body)
				resp.Body.Close()
			}
		})
	}
}

// A semantic lookup compares against every stored question in its scope.
func BenchmarkSimilar(b *testing.B) {
	c := NewCache(CacheConfig{MaxEntries: 10_000, TTLSeconds: 3600, Similarity: 0.97})
	v := make([]float32, 384)
	v[0] = 1
	for i := range 10_000 {
		c.Put(cacheKey{exact: digest{byte(i), byte(i >> 8)}, semantic: true}, v, Reply{})
	}
	other := make([]float32, 384)
	other[1] = 1
	for b.Loop() {
		c.Similar(cacheKey{semantic: true}, other)
	}
}
