package openai

import (
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"os"

	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/capability"
	"github.com/rfizzle/llm/catalog"
	"github.com/rfizzle/llm/decision"
	"github.com/rfizzle/llm/failure"
	"github.com/rfizzle/llm/internal/chatwire"
	"github.com/rfizzle/llm/internal/idle"
)

const (
	defaultOpenAIModel = "gpt-5.6-terra"
	// cheapOpenAIModel is the small model the bounded calls run on: the
	// nano rung of the current generation, the smallest thing the catalog
	// offers that still reasons and still calls a tool.
	cheapOpenAIModel = "gpt-5.6-luna"
)

type Chat struct {
	client chatwire.Client
	model  string
	// Deadline ends a turn whose stream stops writing (internal/idle).
	idle.Deadline
	classify func(error) error
}

const defaultOpenAIBaseURL = "https://api.openai.com/v1"

// Config is everything NewChatWith needs. It reads nothing from the
// environment.
type Config struct {
	// HTTPClient carries the traffic; nil is a plain http.Client. It is
	// copied so that it never follows a redirect, and left as it was.
	HTTPClient *http.Client
	// APIKey is sent as a bearer token; empty sends no Authorization header.
	APIKey string
	// BaseURL is where the API is served; empty is OpenAI's own.
	BaseURL string
	// Model is the one a request names when its options name none; empty is
	// the backend's default.
	Model string
	// StreamIdleSeconds is the idle deadline as the settings spell it
	// (internal/idle).
	StreamIdleSeconds int
}

// NewChat resolves the key and the address the way the other backends do: what
// the caller passed, then the app's variables, then the vendor's own, then the
// config file.
func NewChat(opts llm.ResolveOpts) (*Chat, error) {
	key := cmp.Or(opts.APIKey, os.Getenv(llm.CurrentApp().APIKeyVar()), os.Getenv("OPENAI_API_KEY"), opts.ConfigAPIKey)
	if key == "" {
		return nil, fmt.Errorf("%s is not set", llm.CurrentApp().KeyVars("OPENAI_API_KEY"))
	}
	return NewChatWith(Config{
		HTTPClient:        opts.HTTPClient,
		APIKey:            key,
		BaseURL:           cmp.Or(opts.BaseURL, os.Getenv(llm.CurrentApp().BaseURLVar()), opts.ConfigBaseURL),
		Model:             opts.Model,
		StreamIdleSeconds: opts.StreamIdleSeconds,
	}), nil
}

// NewChatWith builds a provider from a Config, for callers that supply their
// own HTTP client and address.
func NewChatWith(cfg Config) *Chat {
	return &Chat{
		client:   chatwire.NewClient(cfg.HTTPClient, cmp.Or(cfg.BaseURL, defaultOpenAIBaseURL), cfg.APIKey),
		model:    cmp.Or(cfg.Model, defaultOpenAIModel),
		Deadline: idle.Of(cfg.StreamIdleSeconds),
		classify: failure.NewClassifier("openai", llm.CurrentApp().KeyVars("OPENAI_API_KEY"), cfg.APIKey),
	}
}

func (o *Chat) Name() string { return "openai" }

// OffersDecisions answers from the floor: this is OpenAI's own endpoint, so
// the models OpenAI documents the API for are the ones it offers.
func (o *Chat) OffersDecisions(model string) bool { return DecisionsOnFloor(model) }

// Decide sends one Decisions API request.
func (o *Chat) Decide(ctx context.Context, req decision.Request) (decision.Result, error) {
	if req.Model == "" {
		req.Model = o.model
	}
	return PostDecisions(ctx, o.client.HTTP, o.client.BaseURL, o.client.APIKey, o.Name(), req)
}

// ListModels enumerates the account's models from GET /v1/models.
func (o *Chat) ListModels(ctx context.Context) ([]string, error) {
	names, err := o.client.Models(ctx)
	if err != nil {
		return nil, o.classify(err)
	}
	return names, nil
}

func (o *Chat) StreamCompletion(ctx context.Context, messages []llm.Message, opts llm.CompletionOpts) (<-chan llm.StreamEvent, error) {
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
	// A bounded auxiliary call needs a bounded visible answer as well as its
	// completion ceiling. GPT-5.6 accepts this control on chat completions;
	// older models are left on the ordinary request shape.
	if opts.MaxTokens > 0 && ResponsesExplicitCache(req.Model) {
		req.Verbosity = "low"
	}
	// Reasoning effort, fitted to the model: a rung it lacks becomes the
	// highest it has, and a model with no reasoning gets no field, because
	// `reasoning_effort` on gpt-4o is a 400.
	if effort := opts.Effort.Fit(capability.For(req.Model)).OpenAIEffort(); effort != "" {
		req.ReasoningEffort = effort
	}
	// One or the other, never both (llm's provider.go). Strict is on because that
	// is the whole point of asking here — the answer is validated against
	// the schema before it is sent — and it is why the schemas callers
	// declare close every object and require every key they name.
	if schema := opts.SchemaFor(req.Model); schema != nil {
		req.ResponseFormat = &chatwire.ResponseFormat{
			Type:       "json_schema",
			JSONSchema: &chatwire.JSONSchema{Name: schema.Name, Schema: schema.Schema, Strict: true},
		}
	} else if len(opts.Tools) > 0 {
		req.Tools = chatwire.Tools(opts.Tools)
		if opts.ToolChoice != "" {
			req.ToolChoice = opts.ToolChoice
		}
	}
	if ResponsesExplicitCache(req.Model) {
		req.PromptCacheKey = promptCacheKey(req)
		req.PromptCacheOptions = &chatwire.PromptCacheOptions{TTL: "30m"}
	}

	// The stream runs under its own idle deadline, and the request that opens
	// it under the same one: an endpoint that accepts the connection and
	// never answers is the first thing there is to time out (internal/idle).
	// The send is made here, and not on the stream's goroutine, so a request
	// the endpoint refused is the error this returns.
	ctx, watch := o.Guard(ctx)
	resp, err := o.client.Open(ctx, req)
	if err != nil {
		defer watch.Stop()
		return nil, o.classify(watch.Err(err))
	}

	return chatwire.Stream(resp, o.classify, watch, o.client.APIKey), nil
}

// promptCacheKey is the routing key for a request: the hash of the model, the
// system messages and the tool definitions, which stay fixed while a
// conversation grows.
func promptCacheKey(req *chatwire.Request) string {
	var system []chatwire.Message
	for _, m := range req.Messages {
		if m.Role == string(llm.RoleSystem) {
			system = append(system, m)
		}
	}
	messages, _ := json.Marshal(system)
	var tools json.RawMessage
	if len(req.Tools) > 0 {
		tools, _ = json.Marshal(req.Tools)
	}
	return chatPromptCacheKey(req.Model, messages, tools)
}

func init() {
	llm.RegisterBuiltin("openai", func(opts llm.ResolveOpts) (llm.Provider, error) {
		return NewChat(opts)
	})
	llm.RegisterDefaults("openai", llm.ProviderDefaults{
		Model:      defaultOpenAIModel,
		BaseURL:    defaultOpenAIBaseURL,
		CheapModel: cheapOpenAIModel,
	})
	decision.Register("openai", DecisionsOnFloor)
	catalog.Register("openai", []string{
		"gpt-5.6",
		"gpt-5.5",
		"gpt-5.4",
		"gpt-5.4-mini",
		"gpt-5.4-nano",
		"gpt-4.1",
		"gpt-4o",
	})
	// The compatible endpoints and OpenRouter still send through the SDK, and
	// import this package, so their errors are read through this one.
	failure.RegisterErrorShape(errorShape)
}
