package gateway

import (
	"sync"
	"time"
)

type outcome int

const (
	succeeded outcome = iota
	failed
	abandoned // says nothing about the upstream: the client left, or the request itself was bad
)

// Breaker stops calling an upstream that keeps failing, so its callers get their answer
// from the next one at once and not after a timeout.
//
//	closed --5 failures in a row--> open --cooldown over--> one trial call --ok--> closed
//	                                 ^                          |
//	                                 +----------fails-----------+
type Breaker struct {
	threshold int
	cooldown  time.Duration
	now       func() time.Time

	mu        sync.Mutex
	failures  int
	openUntil time.Time // zero when closed
	trial     bool
	epoch     int // goes up each time the state changes
}

func NewBreaker(threshold int, cooldown time.Duration) *Breaker {
	return &Breaker{threshold: threshold, cooldown: cooldown, now: time.Now}
}

// Allow reports whether to call the upstream. If so, done must be called exactly once.
func (b *Breaker) Allow() (done func(outcome, time.Duration), ok bool) {
	b.mu.Lock()
	defer b.mu.Unlock()
	trial := false
	if !b.openUntil.IsZero() {
		if b.trial || b.now().Before(b.openUntil) {
			return nil, false
		}
		b.trial, trial = true, true
	}
	epoch := b.epoch
	return func(o outcome, retryAfter time.Duration) { b.record(epoch, trial, o, retryAfter) }, true
}

func (b *Breaker) record(epoch int, trial bool, o outcome, retryAfter time.Duration) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if epoch != b.epoch {
		return // a slow call from before the state changed; its news is old
	}
	if trial {
		b.trial = false
	}
	switch o {
	case succeeded:
		b.failures = 0
		if trial {
			b.openUntil = time.Time{}
			b.epoch++
		}
	case failed:
		b.failures++
		// "Retry after 20 s" is not a guess. Believe it the first time.
		if trial || retryAfter > 0 || b.failures >= b.threshold {
			b.openUntil = b.now().Add(max(b.cooldown, min(retryAfter, 10*time.Minute)))
			b.failures = 0
			b.epoch++
		}
	}
}

func (b *Breaker) Open() bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	return !b.openUntil.IsZero()
}
