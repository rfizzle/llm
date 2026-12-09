package openrouter

import (
	"context"
	"errors"
	"net/http"
	"testing"

	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/failure"
	"github.com/rfizzle/llm/internal/llmtest"
)

// The gateway's attribution headers go out whichever constructor built the
// provider, and a client the caller handed in is not changed by it.
func TestNewWith_LayersTheGatewaysHeadersOverTheCallersClient(t *testing.T) {
	var got http.Header
	srv := llmtest.HTTP.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		got = r.Header.Clone()
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: [DONE]\n\n"))
	}))
	defer srv.Close()

	client := llmtest.HTTP.Client()
	before := client.Transport
	p := NewWith(Config{HTTPClient: client, APIKey: "k", BaseURL: srv.URL + "/v1"})
	ch, err := p.StreamCompletion(context.Background(), []llm.Message{{Role: llm.RoleUser, Content: "hi"}}, llm.CompletionOpts{})
	if err != nil {
		t.Fatal(err)
	}
	for range ch {
	}
	if got.Get("X-Title") != "acme" || got.Get("X-Session-Id") == "" {
		t.Errorf("headers %v", got)
	}
	if client.Transport != before {
		t.Error("the caller's client was changed")
	}
}

// The catalog's refusal is a classified failure, as the other dialects' is.
func TestListModels_ARefusalIsClassified(t *testing.T) {
	srv := llmtest.HTTP.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusUnauthorized)
		_, _ = w.Write([]byte(`{"error":{"message":"No auth credentials found"}}`))
	}))
	defer srv.Close()
	p := NewWith(Config{HTTPClient: llmtest.HTTP.Client(), APIKey: "k", BaseURL: srv.URL + "/v1"})
	if _, err := p.ListModels(context.Background()); !errors.Is(err, failure.ErrAuth) {
		t.Fatalf("err = %v, want an auth failure", err)
	}
}
