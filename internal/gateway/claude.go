package gateway

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"os"

	"github.com/anthropics/anthropic-sdk-go/v2"
	"github.com/anthropics/anthropic-sdk-go/v2/option"
)

// claude translates between the OpenAI request shape and Anthropic's Messages API.
type claude struct {
	c      UpstreamConfig
	client anthropic.Client
}

// thinkingFloor: Claude's thinking counts towards max_tokens. A caller who asks for 20
// tokens expects 20 tokens of answer, and would get an empty one.
const thinkingFloor = 1024

func newClaude(c UpstreamConfig, client *http.Client) *claude {
	opts := []option.RequestOption{
		option.WithHTTPClient(client),
		option.WithMaxRetries(0), // the gateway decides what to try next
		// The SDK's own span repeats our token counts, so sums would count them twice. An
		// environment variable can also make it record prompts.
		option.WithoutOpenTelemetry(),
	}
	if c.KeyEnv != "" {
		opts = append(opts, option.WithAPIKey(os.Getenv(c.KeyEnv)))
	}
	if c.BaseURL != "" {
		opts = append(opts, option.WithBaseURL(c.BaseURL))
	}
	return &claude{c, anthropic.NewClient(opts...)}
}

// ponytail: no tools and no images. Add them when a caller needs them on Claude; until
// then such requests go to an OpenAI-compatible upstream.
func (*claude) Unsupported(r *Request) string {
	if r.hasTools() {
		return "tools"
	}
	if r.wantsJSON() && r.ResponseFormat.JSONSchema.Schema == nil {
		return "response_format without a json_schema"
	}
	system := true
	for _, m := range r.Messages {
		isSystem := m.Role == "system" || m.Role == "developer"
		switch {
		case m.Content.Other:
			return "content that is not text"
		case m.Role != "user" && m.Role != "assistant" && !isSystem:
			return "messages with role " + m.Role
		case isSystem && !system:
			return "a system message after the first turn"
		}
		system = system && isSystem
	}
	if system {
		return "a request without a user message"
	}
	return ""
}

func (u *claude) params(r *Request) anthropic.MessageNewParams {
	p := anthropic.MessageNewParams{Model: u.c.Model, MaxTokens: 16_000}
	if n := r.Limit(); n > 0 {
		p.MaxTokens = n
		if n < thinkingFloor && u.c.NoThinking {
			p.Thinking = anthropic.ThinkingConfigParamUnion{OfDisabled: &anthropic.ThinkingConfigDisabledParam{}}
		}
	}
	for _, m := range r.Messages {
		block := anthropic.NewTextBlock(m.Content.Text)
		switch m.Role {
		case "user":
			p.Messages = append(p.Messages, anthropic.NewUserMessage(block))
		case "assistant":
			p.Messages = append(p.Messages, anthropic.NewAssistantMessage(block))
		default:
			p.System = append(p.System, anthropic.TextBlockParam{Text: m.Content.Text})
		}
	}
	p.StopSequences = r.stops() // temperature and top_p are left out: current Claude models reject them
	p.OutputConfig.Effort = anthropic.OutputConfigEffort(u.c.Effort)
	if r.wantsJSON() {
		p.OutputConfig.Format = anthropic.JSONOutputFormatParam{Schema: r.ResponseFormat.JSONSchema.Schema}
	}
	return p
}

func (u *claude) Call(ctx context.Context, r *Request, emit func(json.RawMessage) error) (Reply, error) {
	var msg anthropic.Message
	var err error
	if emit == nil {
		var m *anthropic.Message
		if m, err = u.client.Messages.New(ctx, u.params(r)); m != nil {
			msg = *m
		}
	} else {
		msg, err = u.stream(ctx, r, emit)
	}

	reply := Reply{
		// Cached input is cheaper than this counts it. The gateway never asks for caching.
		In:  msg.Usage.InputTokens + msg.Usage.CacheReadInputTokens + msg.Usage.CacheCreationInputTokens,
		Out: msg.Usage.OutputTokens,
	}
	for _, b := range msg.Content {
		if b.Type == "text" {
			reply.Text += b.Text
		}
	}
	reply.Message = textMessage(reply.Text)
	if err != nil {
		var e *anthropic.Error
		if errors.As(err, &e) {
			s := &StatusError{Status: e.StatusCode}
			if e.Response != nil {
				s.RetryAfter = retryAfter(e.Response.Header)
			}
			return reply, s
		}
		return reply, err
	}
	switch msg.StopReason {
	case anthropic.StopReasonEndTurn, anthropic.StopReasonStopSequence:
		reply.Finish = "stop"
	case anthropic.StopReasonMaxTokens, anthropic.StopReasonModelContextWindowExceeded:
		reply.Finish = "length"
	case anthropic.StopReasonRefusal:
		reply.Finish = "content_filter"
	default:
		return reply, errors.New("unusable answer: " + string(msg.StopReason))
	}
	return reply, nil
}

func (u *claude) stream(ctx context.Context, r *Request, emit func(json.RawMessage) error) (msg anthropic.Message, err error) {
	s := u.client.Messages.NewStreaming(ctx, u.params(r))
	defer s.Close()
	for s.Next() {
		event := s.Current()
		if err := msg.Accumulate(event); err != nil {
			return msg, err
		}
		_ = emit(nil) // thinking is not shown, but it is a sign of life
		if event.Type == "content_block_delta" && event.Delta.Type == "text_delta" {
			if err := emit(textDelta(event.Delta.Text)); err != nil {
				return msg, err
			}
		}
	}
	return msg, s.Err()
}
