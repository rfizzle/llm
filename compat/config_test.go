package compat

import (
	"context"
	"net/http"
	"testing"

	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/failure"
	"github.com/rfizzle/llm/internal/llmtest"
)

// A provider built from a Config reads nothing from the environment, names its
// failures after the Name it was given, and has the address and model it was
// given.
func TestNewWith_ReadsNoEnvironmentAndNamesItself(t *testing.T) {
	t.Setenv("ACME_API_KEY", "from-the-app")
	t.Setenv("ACME_BASE_URL", "http://env.invalid/v1")
	var auth []string
	srv := llmtest.HTTP.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		auth = append(auth, r.Header.Get("Authorization"))
		w.WriteHeader(http.StatusUnauthorized)
	}))
	defer srv.Close()

	p := NewWith(Config{HTTPClient: llmtest.HTTP.Client(), BaseURL: srv.URL + "/v1", Name: "gateway", APIKey: ""})
	if p.Name() != "gateway" || p.baseURL != srv.URL+"/v1" || p.model != "llama3" {
		t.Errorf("name %q, base %q, model %q", p.Name(), p.baseURL, p.model)
	}
	_, err := p.StreamCompletion(context.Background(), []llm.Message{{Role: llm.RoleUser, Content: "hi"}}, llm.CompletionOpts{})
	f, ok := failure.As(err)
	if !ok || f.Provider != "gateway" {
		t.Fatalf("failure %+v, err %v", f, err)
	}
	if len(auth) != 1 || auth[0] != "" {
		t.Errorf("Authorization = %q, want none", auth)
	}
}

func TestNewWith_TheKeyThatWasSentIsOnTheFailure(t *testing.T) {
	srv := llmtest.HTTP.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusUnauthorized)
	}))
	defer srv.Close()
	p := NewWith(Config{HTTPClient: llmtest.HTTP.Client(), BaseURL: srv.URL + "/v1", APIKey: "sk-abcd1234"})
	_, err := p.StreamCompletion(context.Background(), []llm.Message{{Role: llm.RoleUser, Content: "hi"}}, llm.CompletionOpts{})
	if f, ok := failure.As(err); !ok || f.KeyTail != "1234" {
		t.Fatalf("failure %+v, err %v", f, err)
	}
}

// A profile's provider does not read the catalog a second time for windows;
// the one New builds does.
func TestNewWith_OnlyNewProbesForWindows(t *testing.T) {
	if NewWith(Config{}).windows {
		t.Error("a provider built from a Config probes the endpoint's catalog")
	}
	p, err := New(llm.ResolveOpts{})
	if err != nil || !p.windows {
		t.Errorf("New: windows %v, err %v", p != nil && p.windows, err)
	}
}
