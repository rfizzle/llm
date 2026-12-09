package anthropic

import (
	"context"
	"net/http"
	"testing"

	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/internal/llmtest"
)

// A provider's key travels in a header net/http does not strip from a
// redirect, and a 307 re-posts the prompt: neither goes anywhere but where the
// caller pointed.
func TestRedirect_IsRefusedNotFollowed(t *testing.T) {
	llmtest.RefusesRedirect(t, func(client *http.Client, baseURL string) error {
		p, err := New(llm.ResolveOpts{APIKey: "test-key", BaseURL: baseURL, HTTPClient: client})
		if err != nil {
			t.Fatal(err)
		}
		ch, err := p.StreamCompletion(context.Background(), []llm.Message{{Role: llm.RoleUser, Content: "hi"}}, llm.CompletionOpts{})
		if err != nil {
			return err
		}
		_, _, _, err = llmtest.Drain(t, ch)
		return err
	})
}
