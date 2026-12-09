package gemini

import (
	"context"
	"encoding/json"
	"testing"
	"time"

	"github.com/rfizzle/llm/failure"
	"github.com/rfizzle/llm/internal/llmtest"
	"google.golang.org/genai"
)

// newTestProvider is a provider that reaches baseURL through the in-memory
// transport, built the way New builds one. It is the one place the tests
// spell the provider out, so a change to how it is made is one edit.
func newTestProvider(t testing.TB, baseURL string, mutate ...func(*Provider)) *Provider {
	t.Helper()
	client, err := genai.NewClient(context.Background(), &genai.ClientConfig{
		APIKey:      "test-key",
		Backend:     genai.BackendGeminiAPI,
		HTTPOptions: genai.HTTPOptions{BaseURL: baseURL},
		HTTPClient:  llmtest.HTTP.Client(),
	})
	if err != nil {
		t.Fatal(err)
	}
	p := &Provider{
		client:   client,
		model:    defaultGeminiModel,
		cache:    newGeminiContextCache(time.Hour, client.Caches.Create),
		classify: failure.NewClassifier("gemini", "ACME_API_KEY", "test-key"),
	}
	for _, m := range mutate {
		m(p)
	}
	return p
}

// wantJSON decodes a fixture written as JSON text.
func wantJSON(t *testing.T, text string) map[string]any {
	t.Helper()
	var out map[string]any
	if err := json.Unmarshal([]byte(text), &out); err != nil {
		t.Fatalf("the fixture is not JSON: %v", err)
	}
	return out
}

// quote is a string as a JSON literal, for splicing into a fixture.
func quote(s string) string {
	raw, _ := json.Marshal(s)
	return string(raw)
}
