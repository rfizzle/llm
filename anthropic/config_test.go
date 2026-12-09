package anthropic

import (
	"context"
	"net/http"
	"sync/atomic"
	"testing"

	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/failure"
	"github.com/rfizzle/llm/internal/llmtest"
)

// originCounting is an origin that answers a turn and counts the requests it
// was asked.
func originCounting(t *testing.T, hits *atomic.Int32) string {
	t.Helper()
	srv := llmtest.HTTP.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		sseEvent(w, "message_start", framingStart)
		sseEvent(w, "message_stop", `{"type":"message_stop"}`)
	}))
	t.Cleanup(srv.Close)
	return srv.URL
}

func runTurn(t *testing.T, p *Provider) {
	t.Helper()
	events, err := p.StreamCompletion(context.Background(), []llm.Message{{Role: llm.RoleUser, Content: "hi"}}, llm.CompletionOpts{})
	if err != nil {
		t.Fatal(err)
	}
	if _, _, _, err := llmtest.Drain(t, events); err != nil {
		t.Fatalf("the turn failed: %v", err)
	}
}

// The address is the caller's word first, then the vendor's own variable, then
// the config file's, the order the other backends use.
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
			t.Setenv("ANTHROPIC_BASE_URL", tc.envValue)
			tc.opts.APIKey = "sk-test"
			tc.opts.HTTPClient = llmtest.HTTP.Client()
			p, err := New(tc.opts)
			if err != nil {
				t.Fatal(err)
			}
			runTurn(t, p)
			if explicit.Load() != tc.wantExplicit || env.Load() != tc.wantEnv || config.Load() != tc.wantConfig {
				t.Errorf("requests (explicit, env, config) = (%d, %d, %d), want (%d, %d, %d)",
					explicit.Load(), env.Load(), config.Load(), tc.wantExplicit, tc.wantEnv, tc.wantConfig)
			}
		})
	}
}

// NewWith is told everything and reads nothing: a gateway profile with its own
// address must not be sent to the one the user's shell names.
func TestNewWith_ReadsNoEnvironment(t *testing.T) {
	var gateway, shell atomic.Int32
	gatewayURL := originCounting(t, &gateway)
	shellURL := originCounting(t, &shell)
	t.Setenv("ANTHROPIC_BASE_URL", shellURL)

	runTurn(t, NewWith(Config{HTTPClient: llmtest.HTTP.Client(), BaseURL: gatewayURL}))
	if gateway.Load() != 1 || shell.Load() != 0 {
		t.Errorf("requests (gateway, shell) = (%d, %d), want (1, 0)", gateway.Load(), shell.Load())
	}
}

// A Config names what its failures are attributed to, and an empty one is
// Anthropic.
func TestNewWith_NamesTheFailures(t *testing.T) {
	for _, tc := range []struct{ name, want string }{{"", "anthropic"}, {"gateway", "gateway"}} {
		srv := llmtest.HTTP.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusUnauthorized)
		}))
		p := NewWith(Config{HTTPClient: llmtest.HTTP.Client(), BaseURL: srv.URL, Name: tc.name})
		events, err := p.StreamCompletion(context.Background(), []llm.Message{{Role: llm.RoleUser, Content: "hi"}}, llm.CompletionOpts{})
		if err != nil {
			t.Fatal(err)
		}
		_, _, _, streamErr := llmtest.Drain(t, events)
		srv.Close()
		if f, ok := failure.As(streamErr); !ok || f.Provider != tc.want {
			t.Errorf("name %q: failure attributed to %v, want %q", tc.name, f, tc.want)
		}
	}
}
