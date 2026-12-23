package gateway

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
)

// Router estimates how likely the small model is to answer correctly. It is a logistic
// regression on the embedding of the question, trained by eval/train_router.py on
// questions the small model has actually answered.
type Router struct {
	Embedder  string    `json:"embedder"`
	Bias      float64   `json:"bias"`
	Weights   []float32 `json:"weights"`
	Threshold float64   `json:"threshold"` // lowest probability that goes to the small model
}

func LoadRouter(path, embedder string) (*Router, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var r Router
	if err := json.Unmarshal(raw, &r); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	if r.Embedder != embedder {
		return nil, fmt.Errorf("%s was trained on embeddings from %q, but the configured embedder is %q", path, r.Embedder, embedder)
	}
	return &r, nil
}

// longPrompt saves the embedding call for texts that cannot fit any small embedder. The
// exact limit is the embedder's own (EmbedderConfig.MaxTokens).
const longPrompt = 6000 // bytes

// Pick returns the tier and why. Every doubt goes to the large model: a wrong "large"
// costs a fraction of a cent, a wrong "small" costs an answer.
func (r *Router) Pick(req *Request, vector []float32) (Tier, string) {
	_, plain := req.lastUser()
	switch {
	case req.hasTools():
		return Large, "tools"
	case !plain:
		return Large, "not plain text"
	case req.textBytes() > longPrompt:
		return Large, "long prompt"
	case r == nil || len(vector) != len(r.Weights):
		return Large, "no estimate"
	}
	p := 1 / (1 + math.Exp(-r.Bias-dot(r.Weights, vector)))
	if p >= r.Threshold {
		return Small, fmt.Sprintf("p=%.2f", p)
	}
	return Large, fmt.Sprintf("p=%.2f", p)
}
