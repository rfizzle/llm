package gemini

import (
	"context"
	"io"
	"net/http"
	"strings"
	"sync"
	"testing"

	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/internal/llmtest"
)

// keyTransport answers every request with a refusal and remembers the key it
// carried.
type keyTransport struct {
	mu   sync.Mutex
	keys []string
}

func (k *keyTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	k.mu.Lock()
	k.keys = append(k.keys, req.Header.Get("x-goog-api-key"))
	k.mu.Unlock()
	return &http.Response{
		StatusCode: http.StatusBadRequest,
		Status:     "400 Bad Request",
		Header:     http.Header{"Content-Type": []string{"application/json"}},
		Body:       io.NopCloser(strings.NewReader(`{"error":{"code":400,"message":"refused","status":"INVALID_ARGUMENT"}}`)),
		Request:    req,
	}, nil
}

// The key is the caller's word first, then the app's variable, then the
// vendor's, then the config file's.
func TestNew_KeyPrecedence(t *testing.T) {
	for _, tc := range []struct {
		name    string
		opts    llm.ResolveOpts
		app     string
		vendor  string
		wantKey string
	}{
		{"explicit over the rest", llm.ResolveOpts{APIKey: "explicit", ConfigAPIKey: "config"}, "app", "vendor", "explicit"},
		{"the app's variable over the vendor's", llm.ResolveOpts{ConfigAPIKey: "config"}, "app", "vendor", "app"},
		{"the vendor's variable over the config file", llm.ResolveOpts{ConfigAPIKey: "config"}, "", "vendor", "vendor"},
		{"the config file when nothing else says", llm.ResolveOpts{ConfigAPIKey: "config"}, "", "", "config"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("ACME_API_KEY", tc.app)
			t.Setenv("GEMINI_API_KEY", tc.vendor)
			rt := &keyTransport{}
			tc.opts.HTTPClient = &http.Client{Transport: rt}
			p, err := New(tc.opts)
			if err != nil {
				t.Fatal(err)
			}
			events, err := p.StreamCompletion(context.Background(), []llm.Message{{Role: llm.RoleUser, Content: "hi"}}, llm.CompletionOpts{})
			if err != nil {
				t.Fatal(err)
			}
			_, _, _, _ = llmtest.Drain(t, events)
			if len(rt.keys) != 1 || rt.keys[0] != tc.wantKey {
				t.Errorf("keys sent = %v, want one %q", rt.keys, tc.wantKey)
			}
		})
	}
}

// The error a missing key gives names where it was looked for.
func TestNew_MissingKeyNamesTheVariables(t *testing.T) {
	t.Setenv("ACME_API_KEY", "")
	t.Setenv("GEMINI_API_KEY", "")
	_, err := New(llm.ResolveOpts{})
	if err == nil || !strings.Contains(err.Error(), "ACME_API_KEY") || !strings.Contains(err.Error(), "GEMINI_API_KEY") {
		t.Fatalf("err = %v", err)
	}
}
