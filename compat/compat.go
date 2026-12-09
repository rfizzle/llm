package compat

import (
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"

	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/capability"
	"github.com/rfizzle/llm/failure"
	"github.com/rfizzle/llm/internal/chatwire"
	"github.com/rfizzle/llm/internal/idle"
)

const (
	defaultCompatBaseURL = "http://localhost:11434/v1"
	defaultCompatModel   = "llama3"
	defaultCompatName    = "openai-compatible"
)

type Provider struct {
	client chatwire.Client
	// windows is set where the endpoint's catalog is read a second time for
	// the fields the model list drops — the context length, which only the
	// runtime serving the weights knows. A provider built over a caller's own
	// client (a gateway profile) does not read it: that client sends through
	// a transport this package did not configure, and the profile file
	// declares its models' windows anyway.
	windows bool
	apiKey  string
	model   string
	baseURL string
	name    string
	// Deadline ends a turn whose stream stops writing (internal/idle).
	idle.Deadline
	classify func(error) error
}

// Config is everything NewWith needs. It reads nothing from the environment.
type Config struct {
	// HTTPClient carries the traffic; nil is a plain http.Client. It is
	// copied so that it never follows a redirect, and left as it was.
	HTTPClient *http.Client
	// APIKey is sent as a bearer token; empty sends no Authorization header,
	// which is a local runtime or a profile route that authenticates by its
	// transport.
	APIKey string
	// BaseURL is where the endpoint is served; empty is a local Ollama's.
	BaseURL string
	// Model is the one a request names when its options name none; empty is
	// the backend's default.
	Model string
	// Name is what the provider's failures are attributed to; empty is
	// "openai-compatible". A gateway profile names itself, so its failures
	// say which gateway.
	Name string
	// StreamIdleSeconds is the idle deadline as the settings spell it
	// (internal/idle).
	StreamIdleSeconds int
}

// New resolves the address, the model and the key from what the caller passed,
// then the app's variables, then the config file. No key is required: a local
// runtime takes none.
func New(opts llm.ResolveOpts) (*Provider, error) {
	p := NewWith(Config{
		HTTPClient:        opts.HTTPClient,
		APIKey:            cmp.Or(opts.APIKey, os.Getenv(llm.CurrentApp().APIKeyVar()), opts.ConfigAPIKey),
		BaseURL:           cmp.Or(opts.BaseURL, os.Getenv(llm.CurrentApp().BaseURLVar()), opts.ConfigBaseURL),
		Model:             opts.Model,
		Name:              cmp.Or(opts.Name, opts.ConfigName),
		StreamIdleSeconds: opts.StreamIdleSeconds,
	})
	p.windows = true
	return p, nil
}

// NewWith builds a provider from a Config, for gateway profiles
// (internal/profile) that supply their own base URL, auth and HTTP transport.
func NewWith(cfg Config) *Provider {
	baseURL := cmp.Or(cfg.BaseURL, defaultCompatBaseURL)
	name := cmp.Or(cfg.Name, defaultCompatName)
	return &Provider{
		client:   chatwire.NewClient(cfg.HTTPClient, baseURL, cfg.APIKey),
		apiKey:   cfg.APIKey,
		model:    cmp.Or(cfg.Model, defaultCompatModel),
		baseURL:  baseURL,
		name:     name,
		Deadline: idle.Of(cfg.StreamIdleSeconds),
		classify: failure.NewClassifier(name, llm.CurrentApp().APIKeyVar(), cfg.APIKey),
	}
}

func (o *Provider) Name() string { return o.name }

// ListModels enumerates whatever the endpoint hosts (GET {base_url}/models).
// This is the only way to know an openai-compatible endpoint's catalog, so
// the /model picker leans on it rather than on a curated list.
func (o *Provider) ListModels(ctx context.Context) ([]string, error) {
	names, err := o.client.Models(ctx)
	if err != nil {
		return nil, o.classify(err)
	}
	return names, nil
}

// maxModelsBody bounds the catalog read. A models listing is a few hundred
// bytes per model and this is a probe nobody asked for, so an endpoint
// answering with something enormous is dropped rather than buffered.
const maxModelsBody = 1 << 20

// endpointModel is one entry of the catalog, read for the context length
// beside the id. There is no standard field for it: vLLM writes
// max_model_len, llama.cpp nests n_ctx under meta, LM Studio writes
// max_context_length, and Ollama writes none at all. A runtime that reports
// nothing is not an answer, and the table and the family floor take it from
// there.
type endpointModel struct {
	ID            string `json:"id"`
	MaxModelLen   int64  `json:"max_model_len"`
	MaxContextLen int64  `json:"max_context_length"`
	ContextLength int64  `json:"context_length"`
	Meta          struct {
		NCtx      int64 `json:"n_ctx"`
		NCtxTrain int64 `json:"n_ctx_train"`
	} `json:"meta"`
}

// window is the length the endpoint will actually serve, preferred over the
// length the weights were trained at — llama.cpp reports both, and a server
// started with a smaller n_ctx than the training window serves the smaller
// one.
func (m endpointModel) window() int64 {
	for _, n := range []int64{m.MaxModelLen, m.MaxContextLen, m.ContextLength, m.Meta.NCtx, m.Meta.NCtxTrain} {
		if n > 0 {
			return n
		}
	}
	return 0
}

// ModelWindows asks the endpoint what context length it serves each model at
// — GET {base_url}/models, the request the catalog already comes from — and
// returns the models that answered, keyed by lower-cased id.
//
// The response is read here rather than with the model list because that
// keeps the id and drops the field this is for. Nothing is classified or logged: this is a background probe against
// an endpoint that may not serve a catalog at all, and a 404 nobody asked for
// is not a failure worth a line in the diagnostic log. The endpoint's real
// problems reach the user through the /model picker's own query.
func (o *Provider) ModelWindows(ctx context.Context) (map[string]int64, error) {
	if !o.windows {
		return nil, nil
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, o.client.BaseURL+"/models", nil)
	if err != nil {
		return nil, err
	}
	if o.apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+o.apiKey)
	}
	resp, err := o.client.HTTP.Do(req)
	if err != nil {
		return nil, err
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("%s: models endpoint returned %s", o.name, resp.Status)
	}
	var body struct {
		Data []endpointModel `json:"data"`
	}
	if err := json.NewDecoder(io.LimitReader(resp.Body, maxModelsBody)).Decode(&body); err != nil {
		return nil, err
	}
	var windows map[string]int64
	for _, m := range body.Data {
		w := m.window()
		if m.ID == "" || w <= 0 {
			continue
		}
		if windows == nil {
			windows = make(map[string]int64, len(body.Data))
		}
		windows[strings.ToLower(m.ID)] = w
	}
	return windows, nil
}

func (o *Provider) StreamCompletion(ctx context.Context, messages []llm.Message, opts llm.CompletionOpts) (<-chan llm.StreamEvent, error) {
	model := o.model
	if opts.Model != "" {
		model = opts.Model
	}

	req := chatwire.NewRequest(model, messages, opts)
	// An openai-compatible endpoint hosts whatever it hosts, so what is
	// known about the model is the only judge of the two fields below; the
	// table answers where it has an entry and the family floor where it
	// does not.
	caps := capability.For(req.Model)
	if opts.MaxTokens > 0 {
		// The ceiling goes in whichever field this endpoint will take.
		// OpenAI deprecated `max_tokens` and its reasoning families refuse
		// it with a 400 that names the field — but Ollama, vLLM and LiteLLM
		// do not agree on whether they know `max_completion_tokens` at all,
		// and the default endpoint here is a local Ollama. So the new field
		// goes out only for a model something describes as reasoning, which
		// is the one case the old field is known to fail; everything else
		// keeps the field every one of those runtimes has always taken.
		if caps.Reasoning {
			req.MaxCompletionTokens = opts.MaxTokens
		} else {
			req.MaxTokens = opts.MaxTokens
		}
	}
	// Reasoning effort is sent only when the model is known to take one.
	// A level fitted to a model nobody could describe is a field a local
	// runtime may refuse.
	if caps.Known {
		if effort := opts.Effort.Fit(caps).OpenAIEffort(); effort != "" {
			req.ReasoningEffort = effort
		}
	}
	if len(opts.Tools) > 0 {
		req.Tools = chatwire.Tools(opts.Tools)
		if opts.ToolChoice != "" {
			req.ToolChoice = opts.ToolChoice
		}
	}

	// The stream and the request that opens it both run under the idle
	// deadline (internal/idle). The send is made here, and not on the
	// stream's goroutine, so a request the endpoint refused is the error this
	// returns.
	ctx, watch := o.Guard(ctx)
	resp, err := o.client.Open(ctx, req)
	if err != nil {
		defer watch.Stop()
		return nil, o.classify(watch.Err(err))
	}

	return chatwire.Stream(ctx, resp, o.classify, watch, o.apiKey), nil
}

func init() {
	llm.RegisterBuiltin("openai-compatible", func(opts llm.ResolveOpts) (llm.Provider, error) {
		return New(opts)
	})
	// No cheap model: this provider points at whatever endpoint the user
	// runs, and the models it serves are the ones they pulled. Naming one
	// here would send the bounded calls to a model the endpoint answers 404
	// for, so they stay on the session model.
	llm.RegisterDefaults("openai-compatible", llm.ProviderDefaults{
		Model:   defaultCompatModel,
		BaseURL: defaultCompatBaseURL,
	})
}
