package openai

import (
	"context"
	"errors"
	"net/http"
	"strings"
	"testing"

	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/failure"
	"github.com/rfizzle/llm/internal/llmtest"
)

// A 200 that is not a chat stream is not an empty answer. A gateway that
// speaks another protocol on the address answered this way, and a turn that
// ended with no text and no error looked like the model had nothing to say.
func notAStreamTurn(t *testing.T, contentType, body, key string) (*failure.Failure, error) {
	t.Helper()
	srv := llmtest.HTTP.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", contentType)
		w.Header().Set("x-request-id", "req_7")
		_, _ = w.Write([]byte(body))
	}))
	defer srv.Close()
	p := NewChatWith(Config{HTTPClient: llmtest.HTTP.Client(), APIKey: key, BaseURL: srv.URL + "/v1"})
	ch, err := p.StreamCompletion(context.Background(), []llm.Message{{Role: llm.RoleUser, Content: "hi"}}, llm.CompletionOpts{})
	if err != nil {
		t.Fatalf("the send was refused: %v", err)
	}
	text, _, _, err := llmtest.Drain(t, ch)
	if text != "" {
		t.Errorf("text = %q", text)
	}
	f, _ := failure.As(err)
	return f, err
}

const unknownOperation = `{"Output":{"__type":"com.amazon.coral.service#UnknownOperationException"},"Version":"1.0","service_tier":"default"}`

func TestNotAStream_AJSONBodyIsAFailure(t *testing.T) {
	for name, body := range map[string]string{"with a trailing newline": unknownOperation + "\n", "without": unknownOperation} {
		t.Run(name, func(t *testing.T) {
			f, err := notAStreamTurn(t, "application/json", body, "sk-test-key-123")
			if f == nil {
				t.Fatalf("err = %v, want a classified failure", err)
			}
			if !errors.Is(err, failure.ErrMalformed) || f.Status != http.StatusOK || f.RequestID != "req_7" {
				t.Errorf("class %q status %d request %q", f.Class, f.Status, f.RequestID)
			}
			for _, want := range []string{`Content-Type "application/json"`, "UnknownOperationException", "not a chat completions event stream"} {
				if !strings.Contains(f.Message, want) {
					t.Errorf("message %q does not say %q", f.Message, want)
				}
			}
		})
	}
}

func TestNotAStream_AnEmptyBodyIsAFailure(t *testing.T) {
	f, err := notAStreamTurn(t, "text/event-stream", "", "sk-test-key-123")
	if f == nil || !errors.Is(err, failure.ErrMalformed) || !strings.Contains(f.Message, "an empty body") {
		t.Fatalf("failure %+v, err %v", f, err)
	}
}

// Chunks that carry neither a choice nor the usage are pings, and a body of
// nothing else is not an answer.
func TestNotAStream_OnlyPingsIsAFailure(t *testing.T) {
	f, err := notAStreamTurn(t, "text/event-stream", "data: {\"id\":\"x\"}\n\ndata: [DONE]\n\n", "sk-test-key-123")
	if f == nil || !errors.Is(err, failure.ErrMalformed) {
		t.Fatalf("failure %+v, err %v", f, err)
	}
}

func TestNotAStream_TheKeyIsNotQuoted(t *testing.T) {
	f, _ := notAStreamTurn(t, "text/html", `<p>rejected sk-live-0123456789abcdef</p>`, "sk-live-0123456789abcdef")
	if f == nil || strings.Contains(f.Message, "0123456789abcdef") || !strings.Contains(f.Message, "[redacted]") {
		t.Fatalf("failure %+v", f)
	}
}

// A stream whose only content is a usage chunk is an answer: it began.
func TestNotAStream_AUsageAloneIsAnAnswer(t *testing.T) {
	f, err := notAStreamTurn(t, "text/event-stream", "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":0}}\n\ndata: [DONE]\n\n", "sk-test-key-123")
	if f != nil || err != nil {
		t.Fatalf("err = %v", err)
	}
}

func streamTurn(t *testing.T, body string) (string, llm.StreamEvent) {
	t.Helper()
	srv := llmtest.HTTP.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("x-request-id", "req_3")
		_, _ = w.Write([]byte(body))
	}))
	defer srv.Close()
	p := NewChatWith(Config{HTTPClient: llmtest.HTTP.Client(), APIKey: "sk-test-key-123", BaseURL: srv.URL + "/v1"})
	ch, err := p.StreamCompletion(context.Background(), []llm.Message{{Role: llm.RoleUser, Content: "hi"}}, llm.CompletionOpts{})
	if err != nil {
		t.Fatal(err)
	}
	var text string
	var last llm.StreamEvent
	for ev := range ch {
		text += ev.Token
		last = ev
	}
	return text, last
}
