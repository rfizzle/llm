package openrouter

import (
	"cmp"
	"context"
	"crypto/sha256"
	"fmt"
	"net/http"
	"os"

	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/cache"
	"github.com/rfizzle/llm/capability"
	"github.com/rfizzle/llm/catalog"
	"github.com/rfizzle/llm/failure"
	"github.com/rfizzle/llm/internal/chatwire"
	"github.com/rfizzle/llm/internal/idle"
)

const (
	defaultOpenRouterBaseURL = "https://openrouter.ai/api/v1"
	// OpenRouter writes the generation with a dot where Anthropic's own API
	// writes a hyphen, and the gateway does not forgive the near miss: it
	// answers `404 No endpoints found for anthropic/claude-sonnet-4-6` to
	// the first request of every session that took the default, and no price
	// table has heard of that id either, so the meter bills the whole
	// conversation at nothing.
	defaultOpenRouterModel = "anthropic/claude-sonnet-4.6"
	// cheapOpenRouterModel is the gateway's spelling of the same Haiku the
	// Anthropic provider names, because the gateway's own default is an
	// Anthropic model and the two should not disagree about which small
	// model that family has.
	cheapOpenRouterModel = "anthropic/claude-haiku-4.5"
)

type Provider struct {
	client chatwire.Client
	apiKey string
	model  string
	// Deadline ends a turn whose stream stops writing (internal/idle).
	idle.Deadline
	classify func(error) error
}

// Config is everything NewWith needs. It reads nothing from the environment.
type Config struct {
	// HTTPClient carries the traffic; nil is a plain http.Client. It is
	// copied, so that it never follows a redirect and so that the gateway's
	// headers and cache marks can be layered over its transport, and it is
	// left as it was.
	HTTPClient *http.Client
	// APIKey is sent as a bearer token; empty sends no Authorization header.
	APIKey string
	// BaseURL is where the API is served; empty is OpenRouter's own.
	BaseURL string
	// Model is the one a request names when its options name none; empty is
	// the backend's default.
	Model string
	// CacheTTL is the session's configured cache lifetime as it was written,
	// empty for the default (llm/cache).
	CacheTTL string
	// StreamIdleSeconds is the idle deadline as the settings spell it
	// (internal/idle).
	StreamIdleSeconds int
}

// New resolves the key and the address the way the other backends do: what the
// caller passed, then the app's variables, then the vendor's own, then the
// config file.
func New(opts llm.ResolveOpts) (*Provider, error) {
	key := cmp.Or(opts.APIKey, os.Getenv(llm.CurrentApp().APIKeyVar()), os.Getenv("OPENROUTER_API_KEY"), opts.ConfigAPIKey)
	if key == "" {
		return nil, fmt.Errorf("%s is not set", llm.CurrentApp().KeyVars("OPENROUTER_API_KEY"))
	}
	return NewWith(Config{
		HTTPClient:        opts.HTTPClient,
		APIKey:            key,
		BaseURL:           cmp.Or(opts.BaseURL, os.Getenv(llm.CurrentApp().BaseURLVar()), opts.ConfigBaseURL),
		Model:             opts.Model,
		CacheTTL:          opts.CacheTTL,
		StreamIdleSeconds: opts.StreamIdleSeconds,
	}), nil
}

// NewWith builds a provider from a Config. The gateway's attribution headers
// and cache marks are layered over the client's transport whichever
// constructor built the provider, so a request carries the same either way.
func NewWith(cfg Config) *Provider {
	// A caller's client keeps its timeout and proxy; the gateway's headers
	// and cache marks are layered over its transport.
	var httpClient http.Client
	if cfg.HTTPClient != nil {
		httpClient = *cfg.HTTPClient
	}
	base := httpClient.Transport
	if base == nil {
		base = http.DefaultTransport
	}
	httpClient.Transport = &openRouterTransport{base: cache.NewMarkTransport(base, cfg.CacheTTL)}

	return &Provider{
		client:   chatwire.NewClient(&httpClient, cmp.Or(cfg.BaseURL, defaultOpenRouterBaseURL), cfg.APIKey),
		apiKey:   cfg.APIKey,
		model:    cmp.Or(cfg.Model, defaultOpenRouterModel),
		Deadline: idle.Of(cfg.StreamIdleSeconds),
		classify: failure.NewClassifier("openrouter", llm.CurrentApp().KeyVars("OPENROUTER_API_KEY"), cfg.APIKey),
	}
}

// openRouterTransport is the one thing this gateway needs said that a request
// has no field for: the attribution headers. They are a property of the wire
// and not of the conversation, so this is where they can be reached.
//
// The cache breakpoints are the other such property and are no longer here.
// They belong to every path that sends this dialect to a gateway, not to this
// provider, so they sit underneath as their own round tripper
// (cache.NewMarkTransport) — which is what a profile route wraps too.
type openRouterTransport struct {
	base http.RoundTripper
}

func (t *openRouterTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	req = req.Clone(req.Context())
	a := llm.CurrentApp()
	if a.URL != "" {
		req.Header.Set("HTTP-Referer", a.URL)
	}
	req.Header.Set("X-Title", a.Name)
	if sessionID, ok := req.Context().Value(openRouterSessionContextKey{}).(string); ok && sessionID != "" {
		req.Header.Set("X-Session-Id", sessionID)
	}
	return t.base.RoundTrip(req)
}

type openRouterSessionContextKey struct{}

// openRouterSessionID gives a conversation one opaque, stable routing key.
// It hashes only the opening that remains present as rounds are appended, so
// concurrent tool calls do not move an otherwise cacheable session to a new
// upstream provider. The content itself never reaches the gateway as a header.
func openRouterSessionID(messages []llm.Message) string {
	h := sha256.New()
	_, _ = h.Write([]byte(llm.CurrentApp().Name + "-openrouter-session\x00"))
	for _, message := range messages {
		switch message.Role {
		case llm.RoleSystem:
			_, _ = h.Write([]byte("system\x00"))
			_, _ = h.Write([]byte(message.Content))
			_, _ = h.Write([]byte{0})
		case llm.RoleUser:
			_, _ = h.Write([]byte("user\x00"))
			_, _ = h.Write([]byte(message.Content))
			return fmt.Sprintf("%s-%x", llm.CurrentApp().Name, h.Sum(nil)[:16])
		}
	}
	return fmt.Sprintf("%s-%x", llm.CurrentApp().Name, h.Sum(nil)[:16])
}

func (o *Provider) Name() string { return "openrouter" }

// ListModels enumerates OpenRouter's catalog from GET /v1/models — hundreds
// of ids, so the picker shows them filtered to the chat-capable ones.
func (o *Provider) ListModels(ctx context.Context) ([]string, error) {
	names, err := o.client.Models(ctx)
	if err != nil {
		return nil, o.classify(err)
	}
	return names, nil
}

func (o *Provider) StreamCompletion(ctx context.Context, messages []llm.Message, opts llm.CompletionOpts) (<-chan llm.StreamEvent, error) {
	model := o.model
	if opts.Model != "" {
		model = opts.Model
	}

	req := chatwire.NewRequest(model, messages, opts)
	if opts.MaxTokens > 0 {
		// The ceiling goes in `max_completion_tokens`: chat completions
		// deprecated `max_tokens` and the reasoning families refuse it
		// outright, answering a 400 that names the field. Only a bounded
		// auxiliary call ever sets a ceiling here — a turn sends none — so
		// the old field failed exactly where nobody was watching.
		req.MaxCompletionTokens = opts.MaxTokens
	}
	// Reasoning effort, fitted to the model: a rung it lacks becomes the
	// highest it has, and a model with no reasoning gets no field, because
	// `reasoning_effort` on gpt-4o is a 400.
	if effort := opts.Effort.Fit(capability.For(req.Model)).OpenAIEffort(); effort != "" {
		req.ReasoningEffort = effort
	}
	if len(opts.Tools) > 0 {
		req.Tools = chatwire.Tools(opts.Tools)
		if opts.ToolChoice != "" {
			req.ToolChoice = opts.ToolChoice
		}
	}

	// The stream and the request that opens it both run under the idle
	// deadline (internal/idle). The send is made here, and not on the
	// stream's goroutine, so a request the gateway refused is the error this
	// returns.
	ctx = context.WithValue(ctx, openRouterSessionContextKey{}, openRouterSessionID(messages))
	ctx, watch := o.Guard(ctx)
	resp, err := o.client.Open(ctx, req)
	if err != nil {
		defer watch.Stop()
		return nil, o.classify(watch.Err(err))
	}

	return chatwire.Stream(ctx, resp, o.classify, watch, o.apiKey), nil
}

func init() {
	llm.RegisterBuiltin("openrouter", func(opts llm.ResolveOpts) (llm.Provider, error) {
		return New(opts)
	})
	llm.RegisterDefaults("openrouter", llm.ProviderDefaults{
		Model:      defaultOpenRouterModel,
		BaseURL:    defaultOpenRouterBaseURL,
		CheapModel: cheapOpenRouterModel,
	})
	catalog.Register("openrouter", []string{
		"anthropic/claude-opus-5",
		"anthropic/claude-sonnet-4.6",
		"anthropic/claude-haiku-4.5",
		"openai/gpt-5.2",
		"google/gemini-3.1-pro-preview",
	})
}
