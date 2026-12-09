package compat

import (
	"context"
	"net/http"
	"testing"

	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/internal/llmtest"
)

// A provider's key and prompt go where the caller pointed and nowhere else: a
// redirect is a failure carrying its status, not a request to another origin.
func TestRedirect_IsRefusedNotFollowed(t *testing.T) {
	llmtest.RefusesRedirect(t, func(client *http.Client, baseURL string) error {
		p := mustNew(t, llm.ResolveOpts{HTTPClient: client, BaseURL: baseURL + "/v1"})
		ch, err := p.StreamCompletion(context.Background(), []llm.Message{{Role: llm.RoleUser, Content: "hi"}}, llm.CompletionOpts{})
		if err != nil {
			return err
		}
		_, _, _, err = llmtest.Drain(t, ch)
		return err
	})
}

func mustNew(t *testing.T, opts llm.ResolveOpts) *Provider {
	t.Helper()
	p, err := New(opts)
	if err != nil {
		t.Fatal(err)
	}
	return p
}
