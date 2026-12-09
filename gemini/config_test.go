package gemini

import (
	"context"
	"io"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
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

// originCounting is an origin that answers a turn and counts the requests it
// was asked.
func originCounting(t *testing.T, hits *atomic.Int32) string {
	t.Helper()
	srv := llmtest.HTTP.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, minimalChunk)
	}))
	t.Cleanup(srv.Close)
	return srv.URL
}

// The address is the caller's word first, then the vendor's own variable, then
// the config file's, then the API's own: the order the other backends use.
func TestNew_BaseURLPrecedence(t *testing.T) {
	var explicit, env, config atomic.Int32
	explicitURL := originCounting(t, &explicit)
	envURL := originCounting(t, &env)
	configURL := originCounting(t, &config)
	// The app's own variable is not read here: this backend answers to the
	// vendor's name for its address.
	t.Setenv("ACME_BASE_URL", "http://never.invalid")

	for _, tc := range []struct {
		name         string
		opts         llm.ResolveOpts
		envValue     string
		wantExplicit int32
		wantEnv      int32
		wantConfig   int32
	}{
		{"explicit over the rest", llm.ResolveOpts{BaseURL: explicitURL, ConfigBaseURL: configURL}, envURL, 1, 0, 0},
		{"the environment over the config file", llm.ResolveOpts{ConfigBaseURL: configURL}, envURL, 0, 1, 0},
		{"the config file when nothing else says", llm.ResolveOpts{ConfigBaseURL: configURL}, "", 0, 0, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			explicit.Store(0)
			env.Store(0)
			config.Store(0)
			t.Setenv("GOOGLE_GEMINI_BASE_URL", tc.envValue)
			tc.opts.APIKey = "test-key"
			tc.opts.HTTPClient = llmtest.HTTP.Client()
			p, err := New(tc.opts)
			if err != nil {
				t.Fatal(err)
			}
			events, err := p.StreamCompletion(context.Background(), []llm.Message{{Role: llm.RoleUser, Content: "hi"}}, llm.CompletionOpts{})
			if err != nil {
				t.Fatal(err)
			}
			if _, _, _, err := llmtest.Drain(t, events); err != nil {
				t.Fatalf("the turn failed: %v", err)
			}
			if explicit.Load() != tc.wantExplicit || env.Load() != tc.wantEnv || config.Load() != tc.wantConfig {
				t.Errorf("requests (explicit, env, config) = (%d, %d, %d), want (%d, %d, %d)",
					explicit.Load(), env.Load(), config.Load(), tc.wantExplicit, tc.wantEnv, tc.wantConfig)
			}
		})
	}
}

// With no address from anywhere the API's own is used, and a trailing slash on
// one that is given does not double up.
func TestNew_TheDefaultAddressAndASlash(t *testing.T) {
	t.Setenv("GOOGLE_GEMINI_BASE_URL", "")
	p, err := New(llm.ResolveOpts{APIKey: "test-key"})
	if err != nil {
		t.Fatal(err)
	}
	if p.baseURL != "https://generativelanguage.googleapis.com" {
		t.Errorf("baseURL = %q", p.baseURL)
	}
	p, err = New(llm.ResolveOpts{APIKey: "test-key", BaseURL: "http://gateway.test/gemini//"})
	if err != nil {
		t.Fatal(err)
	}
	if p.baseURL != "http://gateway.test/gemini" {
		t.Errorf("baseURL = %q", p.baseURL)
	}
}
