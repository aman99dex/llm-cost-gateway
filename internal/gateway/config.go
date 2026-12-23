package gateway

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"slices"
	"strings"
)

// Tier says how much we trust a model with a request, not how big it is.
type Tier string

const (
	Small Tier = "small"
	Large Tier = "large"
)

type Config struct {
	Listen    string           `json:"listen"`
	Upstreams []UpstreamConfig `json:"upstreams"` // tried in this order within a tier
	Embedder  *EmbedderConfig  `json:"embedder"`  // needed for model "auto" and the semantic cache
	Router    string           `json:"router"`    // path to the weights that eval/train_router.py writes
	Cache     CacheConfig      `json:"cache"`
}

type UpstreamConfig struct {
	Name       string  `json:"name"`
	Kind       string  `json:"kind"` // "openai" (anything that speaks that API) or "anthropic"
	BaseURL    string  `json:"base_url"`
	Model      string  `json:"model"`
	KeyEnv     string  `json:"key_env"` // name of the environment variable, never the key itself
	Tier       Tier    `json:"tier"`
	InputUSD   float64 `json:"input_usd_per_million"`
	OutputUSD  float64 `json:"output_usd_per_million"`
	TimeoutS   int     `json:"timeout_s"` // streaming: without a sign of life; otherwise: for the whole answer
	Effort     string  `json:"effort"`    // anthropic only
	NoThinking bool    `json:"thinking_can_be_disabled"`
}

type EmbedderConfig struct {
	BaseURL   string `json:"base_url"`
	Model     string `json:"model"`
	TimeoutMS int    `json:"timeout_ms"`
	MaxTokens int    `json:"max_tokens"` // size of its window; longer texts are not embedded
}

type CacheConfig struct {
	Default    string  `json:"default"` // "off", "exact" or "semantic"; X-Gateway-Cache overrides it per request
	MaxEntries int     `json:"max_entries"`
	TTLSeconds int     `json:"ttl_s"`
	Similarity float64 `json:"similarity"` // lowest cosine similarity that counts as the same question
}

func LoadConfig(path string) (*Config, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	c := Config{
		Listen: "127.0.0.1:8080",
		Cache:  CacheConfig{Default: "exact", MaxEntries: 10_000, TTLSeconds: 3600, Similarity: 0.97},
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields() // a misspelled price would silently make a model free
	if err := dec.Decode(&c); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return &c, c.validate()
}

func (c *Config) validate() error {
	if len(c.Upstreams) == 0 {
		return fmt.Errorf("config: no upstreams")
	}
	if !slices.Contains([]string{"off", "exact", "semantic"}, c.Cache.Default) {
		return fmt.Errorf("config: cache.default %q is not off, exact or semantic", c.Cache.Default)
	}
	if c.Cache.MaxEntries < 1 || c.Cache.TTLSeconds < 1 || c.Cache.Similarity <= 0 || c.Cache.Similarity > 1 {
		return fmt.Errorf("config: cache limits must be positive and similarity at most 1")
	}
	if c.Embedder != nil && c.Embedder.MaxTokens < 1 {
		return fmt.Errorf("config: embedder.max_tokens is missing")
	}
	names := map[string]bool{}
	for i := range c.Upstreams {
		u := &c.Upstreams[i]
		switch {
		case u.Name == "" || names[u.Name]:
			return fmt.Errorf("config: upstream %d needs a unique name", i)
		case u.Kind != "openai" && u.Kind != "anthropic":
			return fmt.Errorf("config: %s: kind %q is not openai or anthropic", u.Name, u.Kind)
		case u.Kind == "openai" && u.BaseURL == "":
			return fmt.Errorf("config: %s: base_url is missing", u.Name)
		case u.Tier != Small && u.Tier != Large:
			return fmt.Errorf("config: %s: tier %q is not small or large", u.Name, u.Tier)
		case u.Model == "" || u.InputUSD < 0 || u.OutputUSD < 0:
			return fmt.Errorf("config: %s: needs a model and prices of 0 or more", u.Name)
		case u.KeyEnv != "" && os.Getenv(u.KeyEnv) == "":
			return fmt.Errorf("config: %s: environment variable %s is not set", u.Name, u.KeyEnv)
		}
		if u.TimeoutS == 0 {
			u.TimeoutS = 60
		}
		names[u.Name] = true
	}
	return nil
}

// ParseTenants reads "team-a:key-a,team-b:key-b".
func ParseTenants(s string) (map[string]string, error) {
	tenants := map[string]string{}
	for pair := range strings.SplitSeq(s, ",") {
		name, key, ok := strings.Cut(strings.TrimSpace(pair), ":")
		if !ok || name == "" || len(key) < 16 {
			return nil, fmt.Errorf("GATEWAY_KEYS must look like name:key,name:key with keys of 16 characters or more")
		}
		if _, dup := tenants[name]; dup {
			return nil, fmt.Errorf("GATEWAY_KEYS names %q twice", name)
		}
		tenants[name] = key
	}
	return tenants, nil
}
