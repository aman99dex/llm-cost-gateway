package gateway

import (
	"bytes"
	"container/list"
	"crypto/sha256"
	"encoding/json"
	"maps"
	"math"
	"slices"
	"strings"
	"sync"
	"time"
	"unicode"
)

// Cache returns earlier answers, for the same request or (only if asked) a similar one.
//
// ponytail: in memory and per process, with a linear scan over one scope. With several
// gateways or very many entries per scope, move it to Redis or pgvector.
type Cache struct {
	maxEntries int
	ttl        time.Duration
	similarity float64
	now        func() time.Time

	mu     sync.Mutex
	recent *list.List // of *entry, most recently used first
	exact  map[digest]*list.Element
	scopes map[digest]map[*list.Element]struct{}
}

type digest [32]byte

// cacheKey splits a request into its question and everything else. Two requests may
// share an answer by similarity only when everything else is identical: the tenant, the
// model, the system prompt, the earlier turns and every parameter.
type cacheKey struct {
	exact    digest
	scope    digest
	tokens   []string // see keyTokens
	semantic bool     // the last message is one plain text question
}

type entry struct {
	key     cacheKey
	vector  []float32
	reply   Reply
	expires time.Time
}

func NewCache(c CacheConfig) *Cache {
	return &Cache{
		maxEntries: c.MaxEntries, ttl: time.Duration(c.TTLSeconds) * time.Second, similarity: c.Similarity,
		now: time.Now, recent: list.New(), exact: map[digest]*list.Element{}, scopes: map[digest]map[*list.Element]struct{}{},
	}
}

func newCacheKey(tenant string, r *Request) (cacheKey, error) {
	rest := maps.Clone(r.raw)
	for _, k := range []string{"stream", "stream_options", "user", "metadata"} { // do not change the answer
		delete(rest, k)
	}
	var k cacheKey
	var err error
	if k.exact, err = hash(tenant, rest); err != nil {
		return k, err
	}
	question, ok := r.lastUser()
	if !ok {
		return k, nil
	}
	var messages []json.RawMessage
	if err := json.Unmarshal(rest["messages"], &messages); err != nil {
		return k, err
	}
	if rest["messages"], err = json.Marshal(messages[:len(messages)-1]); err != nil {
		return k, err
	}
	k.scope, err = hash(tenant, rest)
	k.tokens, k.semantic = keyTokens(question), true
	return k, err
}

func hash(tenant string, v map[string]json.RawMessage) (digest, error) {
	raw, err := json.Marshal(v)
	if err != nil {
		return digest{}, err
	}
	// Decode and encode again, so that key order and spaces inside do not matter.
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var plain any
	if err := dec.Decode(&plain); err != nil {
		return digest{}, err
	}
	canonical, err := json.Marshal([]any{tenant, plain})
	return sha256.Sum256(canonical), err
}

func (c *Cache) Exact(k cacheKey) (Reply, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	el, ok := c.exact[k.exact]
	if !ok || !c.fresh(el) {
		return Reply{}, false
	}
	c.recent.MoveToFront(el)
	return el.Value.(*entry).reply, true
}

// Similar returns the closest stored answer in the same scope, if it is close enough and
// both questions contain the same key tokens.
func (c *Cache) Similar(k cacheKey, vector []float32) (reply Reply, score float64, ok bool) {
	if !k.semantic || vector == nil {
		return Reply{}, 0, false
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	var best *list.Element
	for el := range c.scopes[k.scope] {
		e := el.Value.(*entry)
		if e.vector == nil || !slices.Equal(e.key.tokens, k.tokens) {
			continue
		}
		if s := dot(e.vector, vector); s >= c.similarity && s > score && c.fresh(el) {
			best, score = el, s
		}
	}
	if best == nil {
		return Reply{}, 0, false
	}
	c.recent.MoveToFront(best)
	return best.Value.(*entry).reply, score, true
}

func (c *Cache) Put(k cacheKey, vector []float32, r Reply) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if old, ok := c.exact[k.exact]; ok {
		c.remove(old)
	}
	el := c.recent.PushFront(&entry{key: k, vector: vector, reply: r, expires: c.now().Add(c.ttl)})
	c.exact[k.exact] = el
	if k.semantic {
		if c.scopes[k.scope] == nil {
			c.scopes[k.scope] = map[*list.Element]struct{}{}
		}
		c.scopes[k.scope][el] = struct{}{}
	}
	for c.recent.Len() > c.maxEntries {
		c.remove(c.recent.Back())
	}
}

func (c *Cache) fresh(el *list.Element) bool {
	if c.now().Before(el.Value.(*entry).expires) {
		return true
	}
	c.remove(el)
	return false
}

func (c *Cache) remove(el *list.Element) {
	k := c.recent.Remove(el).(*entry).key
	delete(c.exact, k.exact)
	if s := c.scopes[k.scope]; s != nil {
		delete(s, el)
		if len(s) == 0 {
			delete(c.scopes, k.scope)
		}
	}
}

var negations = map[string]bool{"not": true, "no": true, "never": true, "without": true, "cannot": true, "non": true, "none": true}

// keyTokens returns the words that change the answer but barely move an embedding:
// numbers, negations and names, in order. "From Paris to Rome" and "from Rome to Paris"
// have a similarity of 0.998. eval/cache_eval.py measures what this check is worth.
func keyTokens(text string) []string {
	words := strings.FieldsFunc(text, func(r rune) bool {
		return !unicode.IsLetter(r) && !unicode.IsDigit(r) && r != '_' && r != '\'' && r != '’'
	})
	var keep []string
	for i, w := range words {
		low := strings.ReplaceAll(strings.ToLower(w), "’", "'")
		name := i > 0 && unicode.IsUpper([]rune(w)[0])
		if name || strings.ContainsFunc(w, unicode.IsDigit) || negations[low] || strings.HasSuffix(low, "n't") {
			keep = append(keep, low)
		}
	}
	return keep
}

func dot(a, b []float32) (s float64) {
	if len(a) != len(b) {
		return 0
	}
	for i := range a {
		s += float64(a[i]) * float64(b[i])
	}
	return s
}

func normalize(v []float32) []float32 {
	length := float32(math.Sqrt(dot(v, v)))
	for i := range v {
		v[i] /= length
	}
	return v
}
