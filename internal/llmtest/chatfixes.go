package llmtest

import (
	"errors"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/failure"
)

const (
	hearthBody = `{"Output":{"__type":"com.amazon.coral.service#UnknownOperationException"},"Version":"1.0","service_tier":"default"}`
	fixSaid    = `data: {"choices":[{"index":0,"delta":{"content":"partial"}}]}` + "\n\n"
	fixWhole   = `data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"f","arguments":"{}"}}]}}]}` + "\n\n"
	fixCut     = `data: {"choices":[{"index":1,"delta":{"tool_calls":[{"index":1,"id":"c2","function":{"name":"f","arguments":"{\"pa"}}]}}]}` + "\n\n"
)

// sentStream is a turn against a server answering with the body, as a stream
// unless it says otherwise, and the last event it ended on.
func (d ChatDialect) sentStream(t *testing.T, status int, contentType, body string, header map[string]string) (string, llm.StreamEvent, error) {
	t.Helper()
	srv := HTTP.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", contentType)
		for k, v := range header {
			w.Header().Set(k, v)
		}
		w.WriteHeader(status)
		_, _ = w.Write([]byte(body))
	}))
	defer srv.Close()
	p := d.build(t, srv.URL+"/v1", "sk-test-key-123")
	ch, err := p.StreamCompletion(t.Context(), []llm.Message{{Role: llm.RoleUser, Content: "hi"}}, llm.CompletionOpts{})
	if err != nil {
		return "", llm.StreamEvent{}, err
	}
	var text string
	var last llm.StreamEvent
	for ev := range ch {
		text += ev.Token
		last = ev
	}
	return text, last, last.Err
}

// PinChatFixes checks what a chat dialect does where the wire misbehaves: a
// reply that is not a stream, a stream that reports an error, one cut inside
// a call, and a refusal that names its wait. Every dialect inherits the code;
// each is held to the proof.
func PinChatFixes(t *testing.T, d ChatDialect) {
	t.Helper()
	t.Run("a reply that is not an event stream", d.pinNotAStream)
	t.Run("a stream that reports an error", d.pinStreamError)
	t.Run("a stream cut inside a call", d.pinCutCall)
	t.Run("the wait a refusal asks for", d.pinRetryAfter)
}

func (d ChatDialect) pinNotAStream(t *testing.T) {
	for name, tc := range map[string]struct{ contentType, body string }{
		"a JSON body":                {"application/json", hearthBody},
		"a JSON body with a newline": {"application/json", hearthBody + "\n"},
		"an empty body":              {"text/event-stream", ""},
		"nothing but a ping":         {"text/event-stream", "data: {\"id\":\"x\"}\n\ndata: [DONE]\n\n"},
		"a page that echoes the key": {"text/html", "<p>sk-test-key-123</p>"},
	} {
		t.Run(name, func(t *testing.T) {
			text, _, err := d.sentStream(t, 200, tc.contentType, tc.body, nil)
			var f *failure.Failure
			if !errors.As(err, &f) || !errors.Is(err, failure.ErrMalformed) || f.Status != 200 {
				t.Fatalf("err = %v, want a malformed failure carrying the 200", err)
			}
			if text != "" || !strings.Contains(f.Message, tc.contentType) || strings.Contains(f.Message, "sk-test-key-123") {
				t.Errorf("text %q, message %q", text, f.Message)
			}
		})
	}
}

func (d ChatDialect) pinStreamError(t *testing.T) {
	for name, chunk := range map[string]string{
		"an object":                `{"error":{"message":"upstream failed","code":502}}`,
		"a bare string":            `{"error":"boom"}`,
		"beside a finished choice": `{"id":"x","error":{"message":"upstream failed","code":502},"choices":[{"index":0,"delta":{},"finish_reason":"error"}]}`,
	} {
		t.Run(name, func(t *testing.T) {
			text, last, err := d.sentStream(t, 200, "text/event-stream", fixSaid+fixWhole+"data: "+chunk+"\n\ndata: [DONE]\n\n", nil)
			if _, ok := failure.As(err); !ok || !last.Done {
				t.Fatalf("err = %v, last %+v", err, last)
			}
			if text != "partial" || len(last.ToolCalls) != 1 || last.ToolCalls[0].ID != "c1" {
				t.Errorf("text %q, calls %+v", text, last.ToolCalls)
			}
		})
	}
}

func (d ChatDialect) pinCutCall(t *testing.T) {
	text, last, err := d.sentStream(t, 200, "text/event-stream", fixSaid+fixWhole+fixCut, nil)
	if err != nil || !last.Done {
		t.Fatalf("err = %v, last %+v", err, last)
	}
	if text != "partial" || len(last.ToolCalls) != 1 || last.ToolCalls[0].ID != "c1" {
		t.Errorf("text %q, calls %+v", text, last.ToolCalls)
	}
}

func (d ChatDialect) pinRetryAfter(t *testing.T) {
	_, _, err := d.sentStream(t, 429, "application/json", `{"error":{"message":"Rate limit reached"}}`, map[string]string{"Retry-After": "7", "x-request-id": "req_5"})
	f, ok := failure.As(err)
	if !ok || f.RetryAfter != 7*time.Second || f.RequestID != "req_5" {
		t.Fatalf("failure %+v, err %v", f, err)
	}
}
