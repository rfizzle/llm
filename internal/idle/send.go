package idle

import (
	"context"
	"time"
)

// Grace is how long a send waits for a consumer after the stream's context
// has ended. A consumer that is still draining a cancelled stream is owed its
// terminal event, so the wait is not skipped; a consumer that has gone away
// is not waited on for longer than this.
const Grace = 5 * time.Second

// Grace is the wait a send on this watch gives a consumer once the stream's
// context has ended: the built-in one unless the deadline was given another.
func (w *Watch) Grace() time.Duration {
	if w.grace > 0 {
		return w.grace
	}
	return Grace
}

// WithGrace is a deadline whose sends wait d for a consumer after the context
// ends, for the tests that abandon a stream without waiting the built-in
// grace for it.
func (d Deadline) WithGrace(g time.Duration) Deadline {
	d.grace = g
	return d
}

// Sender is the one way a stream's goroutine hands an event to its consumer.
// It is the stream's own and not shared: the first send it gives up ends all
// of its later ones.
type Sender[E any] struct {
	ctx   context.Context
	ch    chan<- E
	grace time.Duration
	gone  bool
}

// NewSender returns the sender for one stream. ctx is the context the watch
// derived, which ends on the caller's cancellation and on the idle deadline
// alike, and grace is the watch's.
func NewSender[E any](ctx context.Context, ch chan<- E, grace time.Duration) *Sender[E] {
	return &Sender[E]{ctx: ctx, ch: ch, grace: grace}
}

// Send delivers one event and reports whether the consumer took it. It waits
// for the consumer or the context; if the context ends first it waits for the
// consumer a further grace period, so a consumer that is still reading gets
// the terminal event of a cancelled stream, and then gives up. After a send
// has been given up every later one returns false at once, so a goroutine
// that stops sending does not spend a grace period on each event it had left.
func (s *Sender[E]) Send(e E) bool {
	if s.gone {
		return false
	}
	select {
	case s.ch <- e:
		return true
	case <-s.ctx.Done():
	}
	t := time.NewTimer(s.grace)
	defer t.Stop()
	select {
	case s.ch <- e:
		return true
	case <-t.C:
		s.gone = true
		return false
	}
}
