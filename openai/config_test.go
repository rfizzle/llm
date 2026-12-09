package openai

import (
	"context"
	"errors"
	"net/http"
	"testing"

	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/failure"
	"github.com/rfizzle/llm/internal/llmtest"
)

// A provider built from a Config reads nothing from the environment, and an
// empty key sends no Authorization header.
func TestNewChatWith_ReadsNoEnvironmentAndSendsNoKeyThatWasNotGiven(t *testing.T) {
	t.Setenv("OPENAI_API_KEY", "from-the-environment")
	t.Setenv("ACME_API_KEY", "from-the-app")
	var auth []string
	srv := llmtest.HTTP.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		auth = append(auth, r.Header.Get("Authorization"))
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: [DONE]\n\n"))
	}))
	defer srv.Close()

	p := NewChatWith(Config{HTTPClient: llmtest.HTTP.Client(), BaseURL: srv.URL + "/v1"})
	ch, err := p.StreamCompletion(context.Background(), []llm.Message{{Role: llm.RoleUser, Content: "hi"}}, llm.CompletionOpts{})
	if err != nil {
		t.Fatal(err)
	}
	for range ch {
	}
	if len(auth) != 1 || auth[0] != "" {
		t.Errorf("Authorization = %q, want none", auth)
	}
}

// The routing key is the same the transport that used to add it computed, for
// the same system messages and tools: a session's cache is not cold again.
func TestPromptCacheKey_IsTheOneTheTransportComputed(t *testing.T) {
	for _, tc := range []struct {
		name  string
		tools []llm.Tool
		want  string
	}{
		{"with tools", llmtest.PinTools, "acme-ff6a35a6e4ce56852a3200cffb1703bff6c02e79171fa14b3071f05e07562a6e"},
		{"without", nil, "acme-6a132c986f981efcafb74a84114a9348b7602087f93ca7bf5b566442e5d45154"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := llmtest.ChatRequestMap(t, chatDialect, llm.CompletionOpts{Model: "gpt-5.6-terra", Tools: tc.tools}, llmtest.PinMessages)
			if got["prompt_cache_key"] != tc.want {
				t.Errorf("prompt_cache_key = %v, want %v", got["prompt_cache_key"], tc.want)
			}
		})
	}
}

// Only the models the explicit steering is documented for are sent it.
func TestPromptCacheFields_AreSentForGPT56AndNoOtherModel(t *testing.T) {
	for model, want := range map[string]bool{"gpt-5.6-terra": true, "gpt-5.6": true, "gpt-5.5": false, "gpt-4.1": false, "o3": false} {
		got := llmtest.ChatRequestMap(t, chatDialect, llm.CompletionOpts{Model: model}, llmtest.PinMessages)
		_, key := got["prompt_cache_key"]
		_, opts := got["prompt_cache_options"]
		if key != want || opts != want {
			t.Errorf("%s: prompt_cache_key sent %v, prompt_cache_options sent %v, want %v", model, key, opts, want)
		}
	}
}

func TestListModels_ARefusalAndAPageAreClassified(t *testing.T) {
	for _, tc := range []struct {
		name   string
		status int
		body   string
		want   error
	}{
		{"a refused key", 401, `{"error":{"message":"Incorrect API key provided"}}`, failure.ErrAuth},
		{"a page where the list was", 200, `<html>welcome</html>`, failure.ErrMalformed},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srv := llmtest.HTTP.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.WriteHeader(tc.status)
				_, _ = w.Write([]byte(tc.body))
			}))
			defer srv.Close()
			p := NewChatWith(Config{HTTPClient: llmtest.HTTP.Client(), APIKey: "k", BaseURL: srv.URL + "/v1"})
			if _, err := p.ListModels(context.Background()); !errors.Is(err, tc.want) {
				t.Errorf("err = %v, want %v", err, tc.want)
			}
		})
	}
}
