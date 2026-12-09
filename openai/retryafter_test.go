package openai

import (
	"context"
	"net/http"
	"testing"
	"time"

	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/failure"
	"github.com/rfizzle/llm/internal/llmtest"
)

// The wait the API asked for rides the failure the caller's retry reads, and
// it outranks the one a message's prose happens to name.
func TestRefusal_CarriesTheWaitTheResponseAsked(t *testing.T) {
	srv := llmtest.HTTP.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Retry-After", "7")
		w.WriteHeader(http.StatusTooManyRequests)
		_, _ = w.Write([]byte(`{"error":{"message":"Rate limit reached. Please try again in 38s."}}`))
	}))
	defer srv.Close()
	p := NewChatWith(Config{HTTPClient: llmtest.HTTP.Client(), APIKey: "k", BaseURL: srv.URL + "/v1"})
	_, err := p.StreamCompletion(context.Background(), []llm.Message{{Role: llm.RoleUser, Content: "hi"}}, llm.CompletionOpts{})
	f, ok := failure.As(err)
	if !ok || f.RetryAfter != 7*time.Second {
		t.Fatalf("failure %+v, err %v", f, err)
	}
}
