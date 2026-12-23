// Package gateway is an HTTP server that speaks the OpenAI chat completions API and
// sends each request to the cheapest model that is likely to get it right.
package gateway

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"strings"
	"time"

	"go.opentelemetry.io/contrib/instrumentation/net/http/otelhttp"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/metric"
	"go.opentelemetry.io/otel/trace"
)

const maxBody = 4 << 20

var errIdle = errors.New("the model sent nothing for too long")

type model struct {
	UpstreamConfig
	Upstream
	breaker *Breaker
}

func (m *model) price(r Reply) float64 {
	return (float64(r.In)*m.InputUSD + float64(r.Out)*m.OutputUSD) / 1e6
}

type Server struct {
	cfg      *Config
	tenants  map[string][32]byte // name -> hash of its key
	models   []*model
	embedder *Embedder
	embedOK  *Breaker
	router   *Router
	cache    *Cache
	tel      *instruments
}

func New(cfg *Config, tenants map[string]string) (*Server, error) {
	client := &http.Client{Transport: otelhttp.NewTransport(http.DefaultTransport)}
	s := &Server{cfg: cfg, tenants: map[string][32]byte{}, cache: NewCache(cfg.Cache), embedOK: NewBreaker(3, 10*time.Second)}
	for name, key := range tenants {
		s.tenants[name] = sha256.Sum256([]byte(key))
	}
	for _, c := range cfg.Upstreams {
		m := &model{UpstreamConfig: c, breaker: NewBreaker(5, 30*time.Second)}
		if c.Kind == "anthropic" {
			m.Upstream = newClaude(c, client)
		} else {
			m.Upstream = newOpenAI(c, client)
		}
		s.models = append(s.models, m)
	}
	var err error
	if cfg.Embedder != nil {
		s.embedder = NewEmbedder(cfg.Embedder, client)
		if cfg.Router != "" {
			if s.router, err = LoadRouter(cfg.Router, cfg.Embedder.Model); err != nil {
				return nil, err
			}
		}
	}
	s.tel, err = newInstruments()
	return s, err
}

func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, _ *http.Request) {
		open := []string{}
		for _, m := range s.models {
			if m.breaker.Open() {
				open = append(open, m.Name)
			}
		}
		writeJSON(w, http.StatusOK, map[string]any{"status": "ok", "open_breakers": open})
	})
	mux.Handle("POST /v1/chat/completions", otelhttp.NewHandler(http.HandlerFunc(s.chat), "POST /v1/chat/completions"))
	return mux
}

func (s *Server) chat(w http.ResponseWriter, hr *http.Request) {
	tenant, ok := s.authenticate(hr.Header.Get("Authorization"))
	if !ok {
		writeError(w, http.StatusUnauthorized, "unknown API key")
		return
	}
	raw, err := io.ReadAll(http.MaxBytesReader(w, hr.Body, maxBody))
	if err != nil {
		writeError(w, http.StatusRequestEntityTooLarge, "cannot read the request body, or it is larger than 4 MB")
		return
	}
	req, err := ParseRequest(raw)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	if req.Model != "auto" && req.Model != string(Small) && req.Model != string(Large) {
		writeError(w, http.StatusBadRequest, `model must be "auto", "small" or "large"`)
		return
	}
	mode, err := s.cacheMode(hr.Header.Get("X-Gateway-Cache"), req)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	s.answer(hr.Context(), w, tenant, req, mode)
}

func (s *Server) authenticate(header string) (string, bool) {
	key, ok := strings.CutPrefix(header, "Bearer ")
	sum := sha256.Sum256([]byte(key))
	found := ""
	for name, want := range s.tenants { // no early exit: the time must not tell which one matched
		if subtle.ConstantTimeCompare(sum[:], want[:]) == 1 {
			found = name
		}
	}
	return found, ok && found != ""
}

func (s *Server) cacheMode(header string, r *Request) (string, error) {
	mode := s.cfg.Cache.Default
	switch header {
	case "":
		if r.Temperature != nil && *r.Temperature > 0 {
			return "off", nil // the caller asked for variety
		}
	case "off", "exact", "semantic":
		mode = header
	default:
		return "", errors.New("X-Gateway-Cache must be off, exact or semantic")
	}
	return mode, nil
}

// answer is the whole path of a request: cache, route, call, remember.
func (s *Server) answer(ctx context.Context, w http.ResponseWriter, tenant string, req *Request, cacheMode string) {
	span := trace.SpanFromContext(ctx)
	span.SetAttributes(attribute.String("gateway.tenant", tenant), attribute.String("gateway.model", req.Model))
	out := newWriter(w, req)

	var key cacheKey
	if cacheMode != "off" {
		var err error
		if key, err = newCacheKey(tenant, req); err != nil {
			writeError(w, http.StatusBadRequest, "invalid messages")
			return
		}
		if reply, ok := s.cache.Exact(key); ok {
			s.fromCache(ctx, out, tenant, reply, "exact", 1)
			return
		}
	}
	var vector []float32
	if question, ok := req.lastUser(); ok && (cacheMode == "semantic" || req.Model == "auto") {
		vector = s.embed(ctx, question)
	}
	if cacheMode == "semantic" {
		if reply, score, ok := s.cache.Similar(key, vector); ok {
			s.fromCache(ctx, out, tenant, reply, "semantic", score)
			return
		}
	}

	tier, reason := Tier(req.Model), "requested"
	if req.Model == "auto" {
		tier, reason = s.router.Pick(req, vector)
	}
	span.SetAttributes(attribute.String("gateway.tier", string(tier)), attribute.String("gateway.route_reason", reason))
	out.header.Set("X-Gateway-Route", fmt.Sprintf("%s (%s)", tier, reason))

	reply, by, cost, err := s.call(ctx, req, tier, tenant, out)
	span.SetAttributes(attribute.Float64("gateway.cost_usd", cost))
	status := "ok"
	if err != nil {
		status = "error"
	}
	s.tel.requests.Add(ctx, 1, metric.WithAttributes(
		attribute.String("tenant", tenant), attribute.String("tier", string(tier)), attribute.String("cache", "miss"), attribute.String("status", status)))
	when := "" // known only after a stream has begun, so there it goes into HTTP trailers
	if req.Stream {
		when = http.TrailerPrefix
	}
	out.header.Set(when+"X-Gateway-Cost-USD", fmt.Sprintf("%.8f", cost))
	if by != nil {
		out.header.Set(when+"X-Gateway-Upstream", by.Name)
	}
	if err != nil {
		out.fail(err)
		return
	}
	if cacheMode != "off" && reply.Finish == "stop" && weak(req, reply) == "" {
		s.cache.Put(key, vector, reply)
	}
	out.finish(reply)
}

func (s *Server) fromCache(ctx context.Context, out *writer, tenant string, r Reply, how string, score float64) {
	trace.SpanFromContext(ctx).SetAttributes(attribute.String("gateway.cache", how), attribute.Float64("gateway.cache.similarity", score))
	s.tel.requests.Add(ctx, 1, metric.WithAttributes(
		attribute.String("tenant", tenant), attribute.String("cache", how), attribute.String("status", "ok")))
	s.tel.largeCost.Add(ctx, s.largePrice(r), metric.WithAttributes(attribute.String("tenant", tenant)))
	out.header.Set("X-Gateway-Cache", fmt.Sprintf("%s (%.3f)", how, score))
	out.header.Set("X-Gateway-Cost-USD", "0")
	if out.stream {
		_ = out.emit(r.Message)
	}
	out.finish(r)
}

// embed returns nil if there is no vector. The request then goes on without one: no
// semantic cache, and the large model.
func (s *Server) embed(ctx context.Context, text string) []float32 {
	if s.embedder == nil || len(text) > longPrompt {
		return nil
	}
	done, ok := s.embedOK.Allow()
	if !ok {
		return nil
	}
	ctx, span := s.tel.tracer.Start(ctx, "embeddings "+s.embedder.model)
	v, err := s.embedder.Embed(ctx, text)
	endSpan(span, err)
	verdict := judge(ctx, err)
	if errors.Is(err, errTooLong) {
		verdict = succeeded // the embedder is fine
	}
	done(verdict, 0)
	if err != nil {
		slog.WarnContext(ctx, "no embedding", "error", err)
	}
	return v
}

// call tries the models of the tier in order, then those of the large tier. It never
// moves down: a hard question quietly answered by a small model is worse than an error.
// A visibly weak small answer is kept, and returned with a warning if nothing better comes.
func (s *Server) call(ctx context.Context, req *Request, tier Tier, tenant string, out *writer) (Reply, *model, float64, error) {
	candidates := s.inTier(tier)
	if tier != Large {
		candidates = append(candidates, s.inTier(Large)...)
	}

	var total float64
	var worst error
	note := func(m *model, err error) {
		slog.WarnContext(ctx, "upstream not used", "upstream", m.Name, "error", err)
		if worst == nil || badRequest(worst) { // blame the caller only if every model did
			worst = err
		}
	}
	var spare Reply
	var spareFrom *model
	for _, m := range candidates {
		if why := m.Unsupported(req); why != "" {
			note(m, &StatusError{Status: http.StatusBadRequest, Message: m.Name + " does not support " + why})
			continue
		}
		done, ok := m.breaker.Allow()
		if !ok {
			note(m, fmt.Errorf("%s: circuit breaker is open", m.Name))
			continue
		}
		reply, cost, err := s.attempt(ctx, m, req, tenant, out)
		total += cost
		var retry time.Duration
		if e := (*StatusError)(nil); errors.As(err, &e) {
			retry = e.RetryAfter
		}
		done(judge(ctx, err), retry)

		if err == nil {
			why := weak(req, reply)
			if why == "" || out.started || m.Tier == Large {
				return reply, m, total, nil
			}
			// The small model answered, but visibly not well. Pay again for a real answer.
			spare, spareFrom = reply, m
			note(m, fmt.Errorf("%s: %s", m.Name, why))
			continue
		}
		note(m, err)
		if ctx.Err() != nil || out.started {
			return reply, m, total, err // nobody is listening, or half an answer is already out
		}
	}
	if spareFrom != nil {
		out.header.Set("X-Gateway-Warning", weak(req, spare))
		return spare, spareFrom, total, nil
	}
	return Reply{}, nil, total, worst
}

func (s *Server) inTier(t Tier) (found []*model) {
	for _, m := range s.models {
		if m.Tier == t {
			found = append(found, m)
		}
	}
	return found
}

// attempt is one call to one model, with its span, its time limit and its bill.
func (s *Server) attempt(ctx context.Context, m *model, req *Request, tenant string, out *writer) (Reply, float64, error) {
	ctx, span := s.tel.tracer.Start(ctx, "chat "+m.Model, trace.WithSpanKind(trace.SpanKindClient), trace.WithAttributes(
		attribute.String("gen_ai.operation.name", "chat"), attribute.String("gen_ai.provider.name", m.Kind),
		attribute.String("gen_ai.request.model", m.Model), attribute.String("gateway.upstream", m.Name)))

	callCtx, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)
	limit := time.Duration(m.TimeoutS) * time.Second
	idle := time.AfterFunc(limit, func() { cancel(errIdle) })
	defer idle.Stop()
	var emit func(json.RawMessage) error
	if req.Stream {
		emit = func(d json.RawMessage) error {
			idle.Reset(limit)
			if d == nil {
				return nil
			}
			return out.emit(d)
		}
	}
	reply, err := m.Call(callCtx, req, emit)
	if err != nil && context.Cause(callCtx) == errIdle {
		err = errIdle
	}
	if err != nil && reply.Text != "" && reply.Out < int64(len(reply.Text)/4) {
		// A stream that breaks off never sends its usage. Estimate, rather than book it as free.
		reply.In, reply.Out = max(reply.In, int64(req.textBytes()/4)), int64(len(reply.Text)/4)
		span.SetAttributes(attribute.Bool("gateway.usage_estimated", true))
	}

	cost := m.price(reply)
	labels := metric.WithAttributes(attribute.String("tenant", tenant), attribute.String("upstream", m.Name))
	s.tel.cost.Add(ctx, cost, labels)
	s.tel.attempts.Add(ctx, 1, metric.WithAttributes(attribute.String("upstream", m.Name), attribute.Bool("ok", err == nil)))
	if err == nil {
		s.tel.largeCost.Add(ctx, s.largePrice(reply), metric.WithAttributes(attribute.String("tenant", tenant)))
	}
	span.SetAttributes(attribute.Int64("gen_ai.usage.input_tokens", reply.In), attribute.Int64("gen_ai.usage.output_tokens", reply.Out),
		attribute.Float64("gateway.cost_usd", cost), attribute.StringSlice("gen_ai.response.finish_reasons", []string{reply.Finish}))
	endSpan(span, err)
	return reply, cost, err
}

func (s *Server) largePrice(r Reply) float64 {
	if large := s.inTier(Large); len(large) > 0 {
		return large[0].price(r)
	}
	return 0
}

// judge decides what a result says about the health of an upstream.
func judge(ctx context.Context, err error) outcome {
	switch {
	case err == nil:
		return succeeded
	case ctx.Err() != nil || badRequest(err): // ctx is the caller's: they hung up
		return abandoned
	}
	return failed
}

// weak names a defect that a program can see in an answer, or "".
func weak(req *Request, r Reply) string {
	switch {
	case r.Finish == "tool_calls":
		return ""
	case strings.TrimSpace(r.Text) == "":
		return "empty answer"
	case r.Finish == "length" && req.Limit() == 0:
		return "answer was cut off"
	case req.wantsJSON() && !json.Valid([]byte(r.Text)):
		return "answer is not JSON"
	}
	return ""
}

// writer renders answers in OpenAI's format, whole or as server-sent events.
type writer struct {
	w       http.ResponseWriter
	header  http.Header
	stream  bool
	usage   bool // the caller asked for a usage chunk
	started bool
	id      string
	model   string
	created int64
}

func newWriter(w http.ResponseWriter, r *Request) *writer {
	return &writer{
		w: w, header: w.Header(), stream: r.Stream, usage: r.StreamOptions != nil && r.StreamOptions.IncludeUsage,
		id: "chatcmpl-" + rand.Text(), model: r.Model, created: time.Now().Unix(),
	}
}

func (o *writer) emit(delta json.RawMessage) error {
	if !o.started {
		o.header.Set("Content-Type", "text/event-stream")
		o.header.Set("Cache-Control", "no-cache")
		o.w.WriteHeader(http.StatusOK)
		o.started = true
	}
	return o.chunk([]any{map[string]any{"index": 0, "delta": delta, "finish_reason": nil}}, nil)
}

func (o *writer) chunk(choices []any, usage any) error {
	c := map[string]any{"id": o.id, "object": "chat.completion.chunk", "created": o.created, "model": o.model, "choices": choices}
	if usage != nil {
		c["usage"] = usage
	}
	b, err := json.Marshal(c)
	if err != nil {
		return err
	}
	return o.event(b)
}

func (o *writer) event(b []byte) error {
	if _, err := fmt.Fprintf(o.w, "data: %s\n\n", b); err != nil {
		return err
	}
	return http.NewResponseController(o.w).Flush()
}

func (o *writer) finish(r Reply) {
	usage := map[string]int64{"prompt_tokens": r.In, "completion_tokens": r.Out, "total_tokens": r.In + r.Out}
	if !o.stream {
		writeJSON(o.w, http.StatusOK, map[string]any{
			"id": o.id, "object": "chat.completion", "created": o.created, "model": o.model, "usage": usage,
			"choices": []any{map[string]any{"index": 0, "message": r.Message, "finish_reason": r.Finish}},
		})
		return
	}
	if !o.started {
		_ = o.emit(textDelta("")) // sends the headers of an empty answer
	}
	_ = o.chunk([]any{map[string]any{"index": 0, "delta": map[string]any{}, "finish_reason": r.Finish}}, nil)
	if o.usage {
		_ = o.chunk([]any{}, usage)
	}
	_ = o.event([]byte("[DONE]"))
}

func (o *writer) fail(err error) {
	if o.started {
		// The status line is long gone. No [DONE] either, so that nobody takes half an answer for a whole one.
		b, _ := json.Marshal(errorBody("the model stopped in the middle of its answer"))
		_ = o.event(b)
		return
	}
	if badRequest(err) {
		writeError(o.w, http.StatusBadRequest, err.Error())
		return
	}
	writeError(o.w, http.StatusBadGateway, "no model could answer") // details are in the log and the trace
}

func errorBody(msg string) map[string]any {
	return map[string]any{"error": map[string]string{"message": msg, "type": "gateway_error"}}
}

func writeError(w http.ResponseWriter, status int, msg string) { writeJSON(w, status, errorBody(msg)) }

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}
