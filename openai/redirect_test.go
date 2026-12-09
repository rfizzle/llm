package openai

import (
	"context"
	"net/http"
	"testing"

	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/decision"
	"github.com/rfizzle/llm/internal/llmtest"
)

// A provider's key and prompt go where the caller pointed and nowhere else: a
// redirect is a failure carrying its status, not a request to another origin.
func TestRedirect_IsRefusedNotFollowed(t *testing.T) {
	llmtest.RefusesRedirect(t, func(client *http.Client, baseURL string) error {
		p := NewChatWith(Config{HTTPClient: client, APIKey: "test-key", BaseURL: baseURL + "/v1"})
		ch, err := p.StreamCompletion(context.Background(), []llm.Message{{Role: llm.RoleUser, Content: "hi"}}, llm.CompletionOpts{})
		if err != nil {
			return err
		}
		_, _, _, err = llmtest.Drain(t, ch)
		return err
	})
}

// The exported Decisions call is held to the same rule, over whatever client
// the caller hands it.
func TestRedirect_DecisionsIsRefusedNotFollowed(t *testing.T) {
	llmtest.RefusesRedirect(t, func(client *http.Client, baseURL string) error {
		_, err := PostDecisions(context.Background(), client, baseURL+"/v1", "test-key", "acme",
			decision.Request{Model: "m", Input: "hi"})
		return err
	})
}
