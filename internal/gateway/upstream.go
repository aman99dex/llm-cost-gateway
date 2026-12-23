package gateway

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"strconv"
	"strings"
	"time"
)

// Reply is one finished answer.
type Reply struct {
	Message json.RawMessage // the OpenAI "message" object
	Text    string
	Finish  string // "stop", "length", "tool_calls" or "content_filter"
	In, Out int64  // tokens
}

// Upstream is one model at one provider.
type Upstream interface {
	// Unsupported says why this upstream cannot take the request, or "".
	Unsupported(*Request) string
	// Call asks the model. If emit is not nil, it receives each piece of the answer (an
	// OpenAI "delta" object) as it arrives, and nil for anything else that shows the
	// model is still working. The Reply is filled in as far as the call
	// got, also when it returns an error, because those tokens are paid for.
	Call(ctx context.Context, r *Request, emit func(json.RawMessage) error) (Reply, error)
}

// StatusError is an error answer from a provider. It leaves out the provider's own text,
// which often quotes the prompt and would end up in logs, traces and answers.
type StatusError struct {
	Status     int
	RetryAfter time.Duration
	Message    string // written by us, or empty
}

func (e *StatusError) Error() string {
	if e.Message != "" {
		return e.Message
	}
	return fmt.Sprintf("the model answered with status %d", e.Status)
}

// badRequest: the provider rejects this request. That says nothing about its health.
func badRequest(err error) bool {
	var s *StatusError
	return errors.As(err, &s) && (s.Status == 400 || s.Status == 413 || s.Status == 422)
}

func retryAfter(h http.Header) time.Duration {
	s, err := strconv.Atoi(h.Get("Retry-After"))
	if err != nil || s < 0 {
		return 0
	}
	return time.Duration(s) * time.Second
}

// openAI talks to anything with an OpenAI-compatible chat completions endpoint.
type openAI struct {
	url, model, key string
	client          *http.Client
}

func newOpenAI(c UpstreamConfig, client *http.Client) *openAI {
	return &openAI{strings.TrimSuffix(c.BaseURL, "/") + "/chat/completions", c.Model, os.Getenv(c.KeyEnv), client}
}

func (*openAI) Unsupported(*Request) string { return "" }

type openAIChunk struct {
	Choices []struct {
		Message      json.RawMessage `json:"message"`
		Delta        json.RawMessage `json:"delta"`
		FinishReason *string         `json:"finish_reason"`
	} `json:"choices"`
	Usage *struct {
		In  int64 `json:"prompt_tokens"`
		Out int64 `json:"completion_tokens"`
	} `json:"usage"`
	Error json.RawMessage `json:"error"`
}

func (u *openAI) Call(ctx context.Context, r *Request, emit func(json.RawMessage) error) (Reply, error) {
	body, err := r.body(u.model)
	if err != nil {
		return Reply{}, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, u.url, bytes.NewReader(body))
	if err != nil {
		return Reply{}, err
	}
	req.Header.Set("Content-Type", "application/json")
	if u.key != "" {
		req.Header.Set("Authorization", "Bearer "+u.key)
	}
	resp, err := u.client.Do(req)
	if err != nil {
		return Reply{}, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return Reply{}, &StatusError{Status: resp.StatusCode, RetryAfter: retryAfter(resp.Header)}
	}
	if emit == nil {
		return readWhole(resp.Body)
	}
	return readStream(resp.Body, emit)
}

func readWhole(body io.Reader) (Reply, error) {
	var c openAIChunk
	if err := json.NewDecoder(body).Decode(&c); err != nil {
		return Reply{}, fmt.Errorf("unreadable answer: %w", err)
	}
	if len(c.Choices) == 0 {
		return Reply{}, errors.New("answer has no choices")
	}
	r := Reply{Message: c.Choices[0].Message}
	if c.Usage != nil {
		r.In, r.Out = c.Usage.In, c.Usage.Out
	}
	if f := c.Choices[0].FinishReason; f != nil {
		r.Finish = *f
	}
	var m struct {
		Content string `json:"content"`
	}
	if err := json.Unmarshal(r.Message, &m); err != nil {
		return r, fmt.Errorf("unreadable answer: %w", err)
	}
	r.Text = m.Content
	return r, nil
}

func readStream(body io.Reader, emit func(json.RawMessage) error) (r Reply, err error) {
	var text strings.Builder
	plain := true // only role and content so far, so the message can be rebuilt
	defer func() {
		r.Text = text.String()
		if plain {
			r.Message = textMessage(r.Text)
		}
	}()
	lines := bufio.NewScanner(body)
	lines.Buffer(nil, 4<<20)
	for lines.Scan() {
		data, ok := strings.CutPrefix(lines.Text(), "data:")
		if !ok {
			continue
		}
		if strings.TrimSpace(data) == "[DONE]" {
			break
		}
		var c openAIChunk
		if err := json.Unmarshal([]byte(data), &c); err != nil {
			return r, fmt.Errorf("unreadable stream: %w", err)
		}
		if len(c.Error) > 0 && string(c.Error) != "null" {
			return r, errors.New("the model reported an error in its stream")
		}
		if c.Usage != nil {
			r.In, r.Out = c.Usage.In, c.Usage.Out
		}
		_ = emit(nil)
		if len(c.Choices) == 0 {
			continue
		}
		var d map[string]json.RawMessage
		if err := json.Unmarshal(c.Choices[0].Delta, &d); err != nil {
			return r, fmt.Errorf("unreadable stream: %w", err)
		}
		var s string
		_ = json.Unmarshal(d["content"], &s) // absent or null leaves it empty
		text.WriteString(s)
		if t := string(d["tool_calls"]); t != "" && t != "null" && t != "[]" {
			plain = false
		}
		if f := c.Choices[0].FinishReason; f != nil {
			r.Finish = *f
		}
		if s != "" || !plain {
			if err := emit(c.Choices[0].Delta); err != nil {
				return r, err
			}
		}
	}
	if err := lines.Err(); err != nil {
		return r, err
	}
	if r.Finish == "" {
		return r, io.ErrUnexpectedEOF // the connection closed in the middle of the answer
	}
	return r, nil
}

func textMessage(text string) json.RawMessage {
	b, _ := json.Marshal(map[string]string{"role": "assistant", "content": text})
	return b
}

func textDelta(text string) json.RawMessage {
	b, _ := json.Marshal(map[string]string{"content": text})
	return b
}

// Embedder turns text into a vector of length 1.
type Embedder struct {
	url, model string
	maxTokens  int
	timeout    time.Duration
	client     *http.Client
}

func NewEmbedder(c *EmbedderConfig, client *http.Client) *Embedder {
	timeout := time.Duration(c.TimeoutMS) * time.Millisecond
	if timeout == 0 {
		timeout = 500 * time.Millisecond
	}
	return &Embedder{strings.TrimSuffix(c.BaseURL, "/") + "/embeddings", c.Model, c.MaxTokens, timeout, client}
}

var errTooLong = errors.New("the text does not fit the embedding model")

func (e *Embedder) Embed(ctx context.Context, text string) ([]float32, error) {
	ctx, cancel := context.WithTimeout(ctx, e.timeout)
	defer cancel()
	body, _ := json.Marshal(map[string]string{"model": e.model, "input": text})
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, e.url, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := e.client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, &StatusError{Status: resp.StatusCode, Message: "embeddings"}
	}
	var out struct {
		Data []struct {
			Embedding []float32 `json:"embedding"`
		} `json:"data"`
		Usage struct {
			Tokens int `json:"prompt_tokens"`
		} `json:"usage"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return nil, err
	}
	// Embedders cut long texts off without a word. Two long prompts with the same start then
	// get the same vector, whatever they ask at the end. A full window means "maybe cut".
	if out.Usage.Tokens == 0 {
		return nil, errors.New("embedder does not report its token count")
	}
	if out.Usage.Tokens >= e.maxTokens {
		return nil, errTooLong
	}
	if len(out.Data) != 1 || dot(out.Data[0].Embedding, out.Data[0].Embedding) == 0 {
		return nil, errors.New("embedder returned no vector")
	}
	return normalize(out.Data[0].Embedding), nil
}
