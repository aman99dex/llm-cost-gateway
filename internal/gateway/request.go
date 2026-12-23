package gateway

import (
	"encoding/json"
	"fmt"
	"maps"
	"regexp"
	"strings"
)

// Request is an OpenAI chat completion request. Only the fields the gateway acts on are
// typed. The rest stays in raw and is passed on unchanged.
type Request struct {
	Model          string          `json:"model"`
	Messages       []Message       `json:"messages"`
	Stream         bool            `json:"stream"`
	N              *int            `json:"n"`
	MaxTokens      *int64          `json:"max_tokens"`
	MaxCompletion  *int64          `json:"max_completion_tokens"`
	Temperature    *float64        `json:"temperature"`
	Stop           json.RawMessage `json:"stop"`
	Tools          json.RawMessage `json:"tools"`
	ResponseFormat *struct {
		Type       string `json:"type"`
		JSONSchema struct {
			Schema map[string]any `json:"schema"`
		} `json:"json_schema"`
	} `json:"response_format"`
	StreamOptions *struct {
		IncludeUsage bool `json:"include_usage"`
	} `json:"stream_options"`

	raw map[string]json.RawMessage
}

type Message struct {
	Role    string  `json:"role"`
	Content Content `json:"content"`
}

// Content is the text of a message, sent as a string or as a list of parts.
type Content struct {
	Text  string
	Other bool // has parts that are not text, such as images
}

func (c *Content) UnmarshalJSON(b []byte) error {
	if b[0] != '[' {
		return json.Unmarshal(b, &c.Text) // null leaves it empty
	}
	var parts []struct{ Type, Text string }
	if err := json.Unmarshal(b, &parts); err != nil {
		return err
	}
	texts := make([]string, 0, len(parts))
	for _, p := range parts {
		if p.Type == "text" {
			texts = append(texts, p.Text)
		} else {
			c.Other = true
		}
	}
	c.Text = strings.Join(texts, "\n")
	return nil
}

var fieldName = regexp.MustCompile(`^[a-z0-9_]+$`)

func ParseRequest(body []byte) (*Request, error) {
	var r Request
	if err := json.Unmarshal(body, &r); err != nil {
		return nil, fmt.Errorf("invalid JSON: %w", err)
	}
	if err := json.Unmarshal(body, &r.raw); err != nil {
		return nil, fmt.Errorf("invalid JSON: %w", err)
	}
	// Go also accepts "Messages" for "messages". The typed fields and raw would then
	// disagree about what was asked: we would check one value and send the other.
	for k := range r.raw {
		if !fieldName.MatchString(k) {
			return nil, fmt.Errorf("unknown field %q", k)
		}
	}
	if len(r.Messages) == 0 {
		return nil, fmt.Errorf("messages is empty")
	}
	if r.N != nil && *r.N != 1 {
		return nil, fmt.Errorf("n must be 1")
	}
	return &r, nil
}

// Limit is the caller's own cap on output tokens, or 0.
func (r *Request) Limit() int64 {
	switch {
	case r.MaxCompletion != nil:
		return *r.MaxCompletion
	case r.MaxTokens != nil:
		return *r.MaxTokens
	}
	return 0
}

// stops is the "stop" field, which may be one string or a list.
func (r *Request) stops() (list []string) {
	var one string
	if json.Unmarshal(r.Stop, &one) == nil && one != "" {
		return []string{one}
	}
	_ = json.Unmarshal(r.Stop, &list)
	return list
}

func (r *Request) wantsJSON() bool {
	return r.ResponseFormat != nil && r.ResponseFormat.Type != "text"
}

func (r *Request) hasTools() bool {
	return len(r.Tools) > 0 && string(r.Tools) != "null" && string(r.Tools) != "[]"
}

// lastUser is the question being asked, if the last message is a plain text one.
func (r *Request) lastUser() (string, bool) {
	m := r.Messages[len(r.Messages)-1]
	return m.Content.Text, m.Role == "user" && !m.Content.Other && m.Content.Text != ""
}

func (r *Request) textBytes() (n int) {
	for _, m := range r.Messages {
		n += len(m.Content.Text)
	}
	return n
}

// body is the request for an OpenAI-compatible upstream.
func (r *Request) body(model string) ([]byte, error) {
	out := maps.Clone(r.raw)
	out["model"], _ = json.Marshal(model)
	delete(out, "stream_options")
	if r.Stream {
		out["stream_options"] = json.RawMessage(`{"include_usage":true}`) // without it a stream has no price
	}
	return json.Marshal(out)
}
