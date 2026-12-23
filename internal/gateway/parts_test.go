package gateway

import (
	"slices"
	"testing"
	"time"
)

func TestBreaker(t *testing.T) {
	now := time.Unix(0, 0)
	b := NewBreaker(3, 30*time.Second)
	b.now = func() time.Time { return now }
	call := func(o outcome, retry time.Duration) bool {
		done, ok := b.Allow()
		if ok {
			done(o, retry)
		}
		return ok
	}

	call(failed, 0)
	call(failed, 0)
	call(succeeded, 0) // a success starts the count again
	call(failed, 0)
	call(failed, 0)
	call(abandoned, 0) // says nothing either way
	if b.Open() {
		t.Fatal("opened before 3 failures in a row")
	}
	slow, _ := b.Allow() // these two are still running while the breaker opens
	slower, _ := b.Allow()
	call(failed, 0)
	if !b.Open() || call(succeeded, 0) {
		t.Fatal("should be open after 3 failures in a row")
	}
	slow(succeeded, 0)
	if !b.Open() {
		t.Fatal("a call from before the breaker opened must not close it")
	}

	now = now.Add(31 * time.Second)
	trial, ok := b.Allow()
	if _, second := b.Allow(); !ok || second {
		t.Fatal("exactly one trial call should pass after the cooldown")
	}
	trial(abandoned, 0) // the caller hung up: the next call becomes the trial
	if !call(failed, 0) || call(succeeded, 0) {
		t.Fatal("a failed trial should open the breaker again")
	}
	now = now.Add(31 * time.Second)
	if !call(succeeded, 0) || b.Open() {
		t.Fatal("a good trial should close the breaker")
	}
	slower(failed, time.Minute)
	if b.Open() {
		t.Fatal("a failure from before the outage must not open the breaker again")
	}

	call(failed, time.Minute)
	now = now.Add(59 * time.Second)
	if call(succeeded, 0) {
		t.Fatal("Retry-After should be believed the first time, for its full length")
	}
}

func TestKeyTokens(t *testing.T) {
	for _, c := range []struct {
		a, b string
		same bool
	}{
		{"cancel order 1041", "cancel order 1042", false},
		{"can I eat this", "can I not eat this", false},
		{"it does work", "it doesn't work", false},
		{"fly from Paris to Rome", "fly from Paris to Oslo", false},
		{"fly from Paris to Rome", "fly from Rome to Paris", false},
		{"How do I reset my password?", "how can I reset my password", true},
	} {
		if got := slices.Equal(keyTokens(c.a), keyTokens(c.b)); got != c.same {
			t.Errorf("%q and %q: same = %v (%v, %v)", c.a, c.b, got, keyTokens(c.a), keyTokens(c.b))
		}
	}
}

func parse(t *testing.T, body string) *Request {
	t.Helper()
	r, err := ParseRequest([]byte(body))
	if err != nil {
		t.Fatal(err)
	}
	return r
}

func TestCacheKeyScope(t *testing.T) {
	key := func(tenant, body string) cacheKey {
		k, err := newCacheKey(tenant, parse(t, body))
		if err != nil {
			t.Fatal(err)
		}
		return k
	}
	base := key("a", `{"model":"auto","messages":[{"role":"system","content":"S"},{"role":"user","content":"hi"}]}`)
	if k := key("a", `{ "messages":[{"content":"S","role":"system"},{"role":"user","content":"hi"}], "model":"auto", "stream":true}`); k.exact != base.exact {
		t.Error("spacing, key order and stream must not change the key")
	}
	for name, k := range map[string]cacheKey{
		"tenant":        key("b", `{"model":"auto","messages":[{"role":"system","content":"S"},{"role":"user","content":"hi"}]}`),
		"system prompt": key("a", `{"model":"auto","messages":[{"role":"system","content":"T"},{"role":"user","content":"hi"}]}`),
		"parameter":     key("a", `{"model":"auto","max_tokens":5,"messages":[{"role":"system","content":"S"},{"role":"user","content":"hi"}]}`),
		"model":         key("a", `{"model":"large","messages":[{"role":"system","content":"S"},{"role":"user","content":"hi"}]}`),
	} {
		if k.exact == base.exact || k.scope == base.scope {
			t.Errorf("a different %s must not share answers", name)
		}
	}
	if k := key("a", `{"model":"auto","messages":[{"role":"system","content":"S"},{"role":"user","content":"hello"}]}`); k.exact == base.exact || k.scope != base.scope {
		t.Error("a different question should share the scope but not the key")
	}
}

func TestCacheExpiryAndEviction(t *testing.T) {
	now := time.Unix(0, 0)
	c := NewCache(CacheConfig{MaxEntries: 2, TTLSeconds: 60, Similarity: 0.9})
	c.now = func() time.Time { return now }
	k := func(i byte) cacheKey { return cacheKey{exact: digest{i}, scope: digest{9}, semantic: true} }
	v := []float32{1, 0}
	c.Put(k(1), v, Reply{Text: "1"})
	c.Put(k(2), v, Reply{Text: "2"})
	c.Exact(k(1)) // now 2 is the least recently used
	c.Put(k(3), v, Reply{Text: "3"})
	if _, ok := c.Exact(k(2)); ok {
		t.Error("2 should have been evicted")
	}
	if _, _, ok := c.Similar(k(4), []float32{0, 1}); ok {
		t.Error("an unrelated question must not hit")
	}
	if _, _, ok := c.Similar(k(4), v); !ok {
		t.Error("an identical vector should hit")
	}
	now = now.Add(time.Minute)
	if _, _, ok := c.Similar(k(4), v); ok {
		t.Error("expired entries must not hit")
	}
	if c.recent.Len() != 0 || len(c.exact) != 0 || len(c.scopes) != 0 {
		t.Errorf("expired entries left behind: %d %d %d", c.recent.Len(), len(c.exact), len(c.scopes))
	}
}
