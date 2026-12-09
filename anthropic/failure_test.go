package anthropic

import (
	"context"
	"io"
	"net/http"
	"strings"
	"sync/atomic"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/failure"
	"github.com/rfizzle/llm/internal/llmtest"
)

// refusal runs one turn against an origin that answers with the given status,
// headers and body, and returns the failure the turn ended in and how many
// requests the origin was asked.
func refusal(t *testing.T, status int, header map[string]string, body string) (*failure.Failure, int32) {
	t.Helper()
	var hits atomic.Int32
	srv := llmtest.HTTP.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		for k, v := range header {
			w.Header().Set(k, v)
		}
		w.WriteHeader(status)
		_, _ = io.WriteString(w, body)
	}))
	defer srv.Close()
	p := newTestAnthropic(llm.ResolveOpts{APIKey: "sk-test", BaseURL: srv.URL})
	events, err := p.StreamCompletion(context.Background(), []llm.Message{{Role: llm.RoleUser, Content: "hi"}}, llm.CompletionOpts{})
	if err != nil {
		t.Fatal(err)
	}
	_, _, _, streamErr := llmtest.Drain(t, events)
	f, ok := failure.As(streamErr)
	if !ok {
		t.Fatalf("the failure is not classified: %v", streamErr)
	}
	return f, hits.Load()
}

// Whatever the status, a request is sent once. Whether to ask again, and
// when, is the caller's.
func TestFailure_ARefusedRequestIsNotRetried(t *testing.T) {
	for _, status := range []int{408, 409, 429, 500, 529} {
		f, hits := refusal(t, status, map[string]string{"X-Should-Retry": "true"}, `{"error":{"type":"overloaded_error","message":"Overloaded"}}`)
		if hits != 1 {
			t.Errorf("status %d: the origin was asked %d times, want 1", status, hits)
		}
		if f.Status != status {
			t.Errorf("status %d: failure status = %d", status, f.Status)
		}
	}
}

// What the API says about the request, and what it asked of the caller, ride
// the failure.
func TestFailure_CarriesWhatTheResponseSaid(t *testing.T) {
	f, _ := refusal(t, 429, map[string]string{
		"request-id":     "req_011abc",
		"retry-after-ms": "2500",
		"retry-after":    "30",
	}, `{"type":"error","error":{"type":"rate_limit_error","message":"slow down"}}`)

	if f.Class != failure.ClassRateLimit {
		t.Errorf("class = %q", f.Class)
	}
	if f.Code != "rate_limit_error" || f.RequestID != "req_011abc" {
		t.Errorf("code %q, request id %q", f.Code, f.RequestID)
	}
	if f.RetryAfter != 2500*time.Millisecond {
		t.Errorf("RetryAfter = %v, want the millisecond header's 2.5s", f.RetryAfter)
	}
}

// A refusal whose body is not the API's envelope still keeps its status, so
// it is classed by what the status says: a gateway's error page is not a
// reply the model could not have written, it is a server that was not there.
func TestFailure_ABodyThatIsNotJSONKeepsItsStatus(t *testing.T) {
	f, _ := refusal(t, 502, nil, "<html><body>Bad Gateway</body></html>")
	if f.Class != failure.ClassOverloaded || f.Status != 502 {
		t.Errorf("class %q, status %d; want overloaded, 502", f.Class, f.Status)
	}
	if !strings.Contains(f.Message, "Bad Gateway") {
		t.Errorf("message = %q, want the page's own words", f.Message)
	}

	f, _ = refusal(t, 503, nil, "")
	if f.Message != "HTTP 503" || f.Class != failure.ClassOverloaded {
		t.Errorf("an empty body: class %q, message %q", f.Class, f.Message)
	}
}

// The error's type stands in for a message the body did not carry.
func TestFailure_TheTypeStandsInForAMissingMessage(t *testing.T) {
	f, _ := refusal(t, 529, nil, `{"type":"error","error":{"type":"overloaded_error"}}`)
	if f.Message != "overloaded_error" {
		t.Errorf("message = %q", f.Message)
	}
}

// A refusal's body is read to a bound, so a gateway that answers with a body
// that never ends cannot hold the turn or fill memory.
func TestHTTPError_ReadsAtMostTheBound(t *testing.T) {
	var read int
	body := readerFunc(func(p []byte) (int, error) {
		read += len(p)
		for i := range p {
			p[i] = 'x'
		}
		return len(p), nil
	})
	resp := &http.Response{StatusCode: 500, Header: http.Header{}, Body: io.NopCloser(body)}
	err := httpError(resp)
	if read > maxErrorBody+4096 {
		t.Errorf("read %d bytes of a body that never ends, want about %d", read, maxErrorBody)
	}
	if err.Status != 500 || err.Message == "" {
		t.Errorf("refusal = %+v", err)
	}
}

type readerFunc func([]byte) (int, error)

func (f readerFunc) Read(p []byte) (int, error) { return f(p) }

func TestRetryAfter_ReadsTheHeaders(t *testing.T) {
	now := time.Date(2026, 12, 9, 12, 0, 0, 0, time.UTC)
	for _, tc := range []struct {
		name   string
		header map[string]string
		want   time.Duration
	}{
		{"milliseconds", map[string]string{"retry-after-ms": "1500"}, 1500 * time.Millisecond},
		{"milliseconds first", map[string]string{"retry-after-ms": "250", "retry-after": "9"}, 250 * time.Millisecond},
		{"seconds", map[string]string{"retry-after": "7"}, 7 * time.Second},
		{"an HTTP date", map[string]string{"retry-after": now.Add(90 * time.Second).Format(http.TimeFormat)}, 90 * time.Second},
		{"a date already past", map[string]string{"retry-after": now.Add(-time.Minute).Format(http.TimeFormat)}, 0},
		{"negative", map[string]string{"retry-after": "-5"}, 0},
		{"negative milliseconds fall to seconds", map[string]string{"retry-after-ms": "-5", "retry-after": "3"}, 3 * time.Second},
		{"not a number", map[string]string{"retry-after": "soon"}, 0},
		{"too large to hold", map[string]string{"retry-after": "9999999999999999999"}, 0},
		{"none", nil, 0},
	} {
		h := http.Header{}
		for k, v := range tc.header {
			h.Set(k, v)
		}
		if got := retryAfter(h, now); got != tc.want {
			t.Errorf("%s: retryAfter = %v, want %v", tc.name, got, tc.want)
		}
	}
}

// An error the stream reports after it began has no status to give, and keeps
// the id the response was filed under.
func TestFailure_AMidStreamErrorHasNoStatus(t *testing.T) {
	srv := llmtest.HTTP.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("request-id", "req_mid")
		sseEvent(w, "message_start", framingStart)
		sseEvent(w, "error", `{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}`)
	}))
	defer srv.Close()
	p := newTestAnthropic(llm.ResolveOpts{APIKey: "sk-test", BaseURL: srv.URL})
	events, err := p.StreamCompletion(context.Background(), []llm.Message{{Role: llm.RoleUser, Content: "hi"}}, llm.CompletionOpts{})
	if err != nil {
		t.Fatal(err)
	}
	_, _, _, streamErr := llmtest.Drain(t, events)
	f, ok := failure.As(streamErr)
	if !ok {
		t.Fatalf("not classified: %v", streamErr)
	}
	if f.Class != failure.ClassOverloaded || f.Status != 0 || f.Code != "overloaded_error" || f.RequestID != "req_mid" {
		t.Errorf("failure = class %q, status %d, code %q, request id %q", f.Class, f.Status, f.Code, f.RequestID)
	}
}

// A 200 that is not an event stream is not an empty answer. Whatever answered
// — a proxy's JSON, a captive portal's page, nothing at all — is named, so the
// failure says where to look, and it is classed as the reply not being the
// shape that was promised.
func TestFailure_AReplyThatIsNotAnEventStream(t *testing.T) {
	for _, tc := range []struct {
		name, contentType, body string
		wantInMessage           []string
	}{
		{"a JSON body", "application/json", `{"id":"msg_1","type":"message","content":[]}`, []string{"application/json", `"type":"message"`}},
		{"a page", "text/html; charset=utf-8", "<html>\n<body>Sign in to continue</body>\n</html>", []string{"text/html", "Sign in to continue"}},
		{"nothing at all", "text/event-stream", "", []string{"text/event-stream", "an empty body"}},
		{"only comments", "text/event-stream", ": hold\n\n: hold\n\n", []string{"text/event-stream", ": hold"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srv := llmtest.HTTP.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", tc.contentType)
				w.Header().Set("request-id", "req_odd")
				_, _ = io.WriteString(w, tc.body)
			}))
			defer srv.Close()
			p := newTestAnthropic(llm.ResolveOpts{APIKey: "sk-test", BaseURL: srv.URL})
			events, err := p.StreamCompletion(context.Background(), []llm.Message{{Role: llm.RoleUser, Content: "hi"}}, llm.CompletionOpts{})
			if err != nil {
				t.Fatal(err)
			}
			var last llm.StreamEvent
			for ev := range events {
				last = ev
			}
			if !last.Done || last.Err == nil {
				t.Fatalf("the turn should end in a failure, got %+v", last)
			}
			f, ok := failure.As(last.Err)
			if !ok {
				t.Fatalf("not classified: %v", last.Err)
			}
			if f.Class != failure.ClassMalformed || f.Status != 200 || f.RequestID != "req_odd" {
				t.Errorf("class %q, status %d, request id %q", f.Class, f.Status, f.RequestID)
			}
			for _, want := range tc.wantInMessage {
				if !strings.Contains(f.Message, want) {
					t.Errorf("message %q does not say %q", f.Message, want)
				}
			}
		})
	}
}

// The excerpt is bounded, however much the gateway wrote.
func TestFailure_TheExcerptOfAReplyIsBounded(t *testing.T) {
	srv := llmtest.HTTP.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.WriteString(w, strings.Repeat("é", 10000))
	}))
	defer srv.Close()
	p := newTestAnthropic(llm.ResolveOpts{APIKey: "sk-test", BaseURL: srv.URL})
	events, err := p.StreamCompletion(context.Background(), []llm.Message{{Role: llm.RoleUser, Content: "hi"}}, llm.CompletionOpts{})
	if err != nil {
		t.Fatal(err)
	}
	_, _, _, streamErr := llmtest.Drain(t, events)
	f, ok := failure.As(streamErr)
	if !ok {
		t.Fatalf("not classified: %v", streamErr)
	}
	if len(f.Message) > 1024 {
		t.Errorf("the message is %d bytes, want the excerpt bounded", len(f.Message))
	}
	if !utf8.ValidString(f.Message) {
		t.Error("the excerpt was cut inside a character")
	}
}
