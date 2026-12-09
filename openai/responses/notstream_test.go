package responses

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

const proxyBody = `{"Output":{"__type":"com.amazon.coral.service#UnknownOperationException"},"Version":"1.0","service_tier":"default"}`

func lastOfTurn(t *testing.T, contentType, body string) llm.StreamEvent {
	t.Helper()
	srv := llmtest.HTTP.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", contentType)
		w.Header().Set("x-request-id", "req_5")
		_, _ = w.Write([]byte(body))
	}))
	defer srv.Close()
	ch, err := newTestResponses(srv.URL, "gpt-5").StreamCompletion(context.Background(), []llm.Message{{Role: llm.RoleUser, Content: "hi"}}, llm.CompletionOpts{})
	if err != nil {
		t.Fatal(err)
	}
	var last llm.StreamEvent
	for ev := range ch {
		last = ev
	}
	return last
}

// A 200 that is no event stream is a failed turn, not an answer the model
// left empty.
func TestNotAStream_AReplyThatIsNoEventStreamFails(t *testing.T) {
	for name, body := range map[string]string{
		"JSON with no newline":      proxyBody,
		"JSON with a newline":       proxyBody + "\n",
		"an empty body":             "",
		"only comments":             ": ping\n\n: ping\n\n",
		"a page":                    "<html>welcome</html>",
		"data that names no type":   "data: {\"hello\":1}\n\n",
		"data that is not an event": "data: [DONE]\n\n",
	} {
		t.Run(name, func(t *testing.T) {
			last := lastOfTurn(t, "application/json", body)
			if !last.Done || last.Err == nil {
				t.Fatalf("last %+v", last)
			}
			if !errors.Is(last.Err, failure.ErrMalformed) {
				t.Errorf("err = %v, want the malformed class", last.Err)
			}
			f, _ := failure.As(last.Err)
			if f == nil || f.Status != 200 || f.RequestID != "req_5" {
				t.Errorf("failure = %+v", f)
			}
			if !strings.Contains(last.Err.Error(), "application/json") {
				t.Errorf("the message should name the content type: %v", last.Err)
			}
		})
	}
}

func TestNotAStream_TheExcerptNamesHowTheBodyBeganAndLeavesOutTheKey(t *testing.T) {
	last := lastOfTurn(t, "text/html", "<html>you sent Bearer test-key to us</html>")
	msg := last.Err.Error()
	if !strings.Contains(msg, "<html>you sent Bearer") || strings.Contains(msg, "test-key") || !strings.Contains(msg, "[redacted]") {
		t.Errorf("message = %q", msg)
	}
	if last := lastOfTurn(t, "application/json", ""); !strings.Contains(last.Err.Error(), "an empty body") {
		t.Errorf("message = %q", last.Err)
	}
}

// A stream that delivered events and then ended is still finished with what
// it had.
func TestNotAStream_AStreamOfEventsThatEndsWithNoTerminalEventIsNotOne(t *testing.T) {
	last := lastOfTurn(t, "text/event-stream", `data: {"type":"response.output_text.delta","delta":"hi"}`+"\n\n")
	if last.Err != nil || !last.Done {
		t.Errorf("last %+v", last)
	}
}
