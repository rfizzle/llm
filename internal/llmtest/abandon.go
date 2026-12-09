package llmtest

import (
	"context"
	"net/http"
	"testing"
	"time"

	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/internal/idle"
	"github.com/rfizzle/llm/internal/testhttp"
)

// StartStream opens one stream against baseURL under ctx and the given idle
// deadline, the way a backend's own tests build their provider.
type StartStream func(ctx context.Context, baseURL string, d idle.Deadline) (<-chan llm.StreamEvent, error)

// released is how long a test waits for a stream to be let go before it calls
// the stream stuck. It is a failure bound, never a wait a passing test spends.
const released = 10 * time.Second

// abandonServer is an origin that writes first and then behaves as the mode
// says. The handler's writes block until the stream reads them, and fail once
// the stream closes the body, which is how a test sees the stream released.
func abandonServer(t *testing.T, first, filler string, mode string) (*testhttp.Server, <-chan struct{}) {
	t.Helper()
	done := make(chan struct{})
	srv := HTTP.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		defer close(done)
		w.Header().Set("Content-Type", "text/event-stream")
		if _, err := w.Write([]byte(first)); err != nil {
			return
		}
		if f, ok := w.(http.Flusher); ok {
			f.Flush()
		}
		switch mode {
		case "until-cancelled":
			// The stream's end is the end of the body, as it is when the
			// transport fails a request that was cancelled.
			<-r.Context().Done()
			return
		case "after-cancelled":
			// Silent until the stream's context ends, so an idle deadline is
			// what ends it.
			<-r.Context().Done()
		}
		for {
			if _, err := w.Write([]byte(filler)); err != nil {
				return
			}
		}
	}))
	t.Cleanup(srv.Close)
	return srv, done
}

// PinAbandonedStream pins what a stream owes a consumer that stops reading.
// first is wire text that makes the stream yield an event, and filler is a
// comment line the stream turns into a keep-alive. The grace period is
// shortened so no case waits the built-in one.
func PinAbandonedStream(t *testing.T, start StartStream, first, filler string) {
	t.Helper()
	const grace = 20 * time.Millisecond

	for _, tc := range []struct {
		name string
		d    idle.Deadline
	}{
		{"with the idle deadline", idle.Of(0).WithGrace(grace)},
		{"with the idle deadline off", idle.Of(-1).WithGrace(grace)},
	} {
		// A consumer that reads one event and cancels without reading again
		// leaves nothing blocked: the body is closed.
		t.Run("a cancelled and abandoned stream is released "+tc.name, func(t *testing.T) {
			srv, done := abandonServer(t, first, filler, "flood")
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			ch, err := start(ctx, srv.URL, tc.d)
			if err != nil {
				t.Fatal(err)
			}
			if _, ok := <-ch; !ok {
				t.Fatal("the stream ended before its first event")
			}
			cancel()
			waitReleased(t, done)
		})

		// A consumer that cancels and keeps reading is still owed the one
		// terminal event, even when the stream reached it after the
		// cancellation and the consumer was a moment slow to read.
		t.Run("a cancelled stream still ends in one terminal event "+tc.name, func(t *testing.T) {
			srv, _ := abandonServer(t, first, filler, "until-cancelled")
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			ch, err := start(ctx, srv.URL, tc.d.WithGrace(10*time.Second))
			if err != nil {
				t.Fatal(err)
			}
			if _, ok := <-ch; !ok {
				t.Fatal("the stream ended before its first event")
			}
			cancel()
			time.Sleep(50 * time.Millisecond)
			var terminals int
			var last llm.StreamEvent
			for ev := range ch {
				if ev.Done {
					terminals++
				}
				last = ev
			}
			if terminals != 1 || !last.Done {
				t.Errorf("terminal events = %d, last %+v; want exactly one, last", terminals, last)
			}
		})
	}

	// An abandoned consumer and a stream that goes quiet: the idle deadline
	// ends the request and the stream lets itself go.
	t.Run("an idle expiry with an abandoned consumer releases the stream", func(t *testing.T) {
		srv, done := abandonServer(t, first, filler, "after-cancelled")
		ch, err := start(context.Background(), srv.URL, idle.After(Idle).WithGrace(grace))
		if err != nil {
			t.Fatal(err)
		}
		if _, ok := <-ch; !ok {
			t.Fatal("the stream ended before its first event")
		}
		waitReleased(t, done)
	})
}

func waitReleased(t *testing.T, done <-chan struct{}) {
	t.Helper()
	select {
	case <-done:
	case <-time.After(released):
		t.Fatal("the stream was never released: its body is still open")
	}
}
