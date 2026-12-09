package gemini

import (
	"encoding/json"
	"testing"

	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/internal/llmtest"
)

// newTestProvider is a provider that reaches baseURL through the in-memory
// transport, built the way an app builds one. It is the one place the tests
// spell the provider out, so a change to how it is made is one edit.
func newTestProvider(t testing.TB, baseURL string, mutate ...func(*Provider)) *Provider {
	t.Helper()
	p, err := New(llm.ResolveOpts{APIKey: "test-key", BaseURL: baseURL, HTTPClient: llmtest.HTTP.Client()})
	if err != nil {
		t.Fatal(err)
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
