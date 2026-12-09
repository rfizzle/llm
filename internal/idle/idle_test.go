package idle

import (
	"context"
	"testing"
	"time"
)

// The setting as the file spells it: unset is the built-in deadline, a number
// is that many seconds, and a negative is a machine that would rather wait.
func TestIdle_TheSettingIsReadAsWritten(t *testing.T) {
	for _, tc := range []struct {
		name    string
		seconds int
		want    time.Duration
	}{
		{"unset", 0, Default},
		{"seconds", 30, 30 * time.Second},
		{"off", -1, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := Of(tc.seconds).Idle(); got != tc.want {
				t.Errorf("%d seconds = %s, want %s", tc.seconds, got, tc.want)
			}
		})
	}
}

// The deadline is switched off by a negative, and a stream under it is left
// alone. A stalled endpoint would hang the turn, so the case is checked
// against a live one: what is being demanded is that nothing cancels it.
func TestIdle_ADeadlineTurnedOffCancelsNothing(t *testing.T) {
	ctx, watch := Deadline{after: -1}.Guard(context.Background())
	defer watch.Stop()
	watch.Alive()
	time.Sleep(2 * time.Millisecond)
	if err := ctx.Err(); err != nil {
		t.Errorf("a stream with no deadline should not be cancelled: %v", err)
	}
	if err := watch.Err(nil); err != nil {
		t.Errorf("a stream with no deadline reports no idle failure, got %v", err)
	}
}

func TestSender_DeliversWhileTheConsumerReads(t *testing.T) {
	ch := make(chan int)
	s := NewSender(context.Background(), ch, time.Second)
	go func() { <-ch }()
	if !s.Send(1) {
		t.Error("an event a consumer was reading for was not delivered")
	}
}

// A consumer still draining a cancelled stream is owed what is left, so the
// context ending is not by itself a reason to drop an event.
func TestSender_ADrainingConsumerIsStillServedAfterCancellation(t *testing.T) {
	ch := make(chan int)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	s := NewSender(ctx, ch, 10*time.Second)
	go func() {
		time.Sleep(20 * time.Millisecond)
		<-ch
	}()
	if !s.Send(1) {
		t.Error("an event was dropped while the consumer was still reading")
	}
}

// After one send is given up the rest return at once, so a goroutine that has
// many events left does not wait a grace period on each.
func TestSender_AGivenUpSendEndsTheRest(t *testing.T) {
	ch := make(chan int)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	s := NewSender(ctx, ch, 10*time.Millisecond)
	if s.Send(1) {
		t.Fatal("an event nobody read was reported delivered")
	}
	start := time.Now()
	for range 100 {
		if s.Send(2) {
			t.Fatal("a send after one was given up was delivered")
		}
	}
	if elapsed := time.Since(start); elapsed > 500*time.Millisecond {
		t.Errorf("later sends took %s; they should return at once", elapsed)
	}
}

func TestWatch_GraceIsTheBuiltInUnlessSet(t *testing.T) {
	_, w := Deadline{}.Guard(context.Background())
	if w.Grace() != Grace {
		t.Errorf("grace = %s, want %s", w.Grace(), Grace)
	}
	_, w = After(time.Second).WithGrace(time.Millisecond).Guard(context.Background())
	defer w.Stop()
	if w.Grace() != time.Millisecond {
		t.Errorf("grace = %s, want 1ms", w.Grace())
	}
}
