package responses

// The OpenAI Responses API (POST /v1/responses) — the dialect the GPT-5
// family is served through, and the one gateways route those models to.
//
// It is not the chat-completions shape with different field names: the
// conversation is a flat list of typed input items rather than messages with
// attached tool calls, tools are flattened, and the stream is a sequence of
// named events instead of choice deltas. That is enough difference to want
// its own provider rather than a translation layer inside the compat one.

import (
	"bytes"
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"sync"

	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/attachment"
	"github.com/rfizzle/llm/capability"
	"github.com/rfizzle/llm/catalog"
	"github.com/rfizzle/llm/decision"
	"github.com/rfizzle/llm/failure"
	"github.com/rfizzle/llm/internal/chatwire"
	"github.com/rfizzle/llm/internal/httpclient"
	"github.com/rfizzle/llm/internal/idle"
	llmopenai "github.com/rfizzle/llm/openai"
)

const (
	defaultResponsesModel   = "gpt-5.6-terra"
	defaultResponsesBaseURL = "https://api.openai.com/v1"
	// cheapResponsesModel is the same nano rung the chat-completions
	// provider names; this API serves it too.
	cheapResponsesModel = "gpt-5.6-luna"
	// includeEncryptedReasoning asks for the round's thinking to come back
	// sealed. It is the only way to get it from a request that stores
	// nothing, and the whole of what makes reasoning replayable here.
	includeEncryptedReasoning = "reasoning.encrypted_content"
)

// Provider speaks the Responses API over a plain HTTP client, so a
// gateway profile's rewriting transport (internal/profile) applies to it the
// same way it applies to every other openai-shaped provider.
type Provider struct {
	client  *http.Client
	apiKey  string
	baseURL string
	model   string
	name    string
	// Deadline ends a turn whose stream stops writing (internal/idle). This is
	// the dialect that needs it most: the client below is a plain one, so a
	// gateway that sends headers and stops writing is otherwise read here
	// forever.
	idle.Deadline
	classify func(error) error
	// route is which bearer this provider sends and which request shape it
	// is held to: an API key, or a ChatGPT plan's access token. tokens is
	// the plan's source and nil on the key route.
	route  responsesRoute
	tokens llm.TokenSource
	// labels are the plan catalog's display names by slug, kept from the
	// last listing for the picker to draw; nil on the key route.
	labelsMu sync.Mutex
	labels   map[string]string
}

// responsesRoute is the bearer a provider sends and the shape its requests
// take on the way out.
type responsesRoute int

const (
	routeAPIKey responsesRoute = iota
	routeChatGPTPlan
)

func New(opts llm.ResolveOpts) (*Provider, error) {
	key := cmp.Or(opts.APIKey, os.Getenv(llm.CurrentApp().APIKeyVar()), os.Getenv("OPENAI_API_KEY"), opts.ConfigAPIKey)
	if key == "" {
		return nil, fmt.Errorf("%s is not set", llm.CurrentApp().KeyVars("OPENAI_API_KEY"))
	}
	baseURL := cmp.Or(opts.BaseURL, os.Getenv(llm.CurrentApp().BaseURLVar()), opts.ConfigBaseURL, defaultResponsesBaseURL)
	return NewWith(Config{
		HTTPClient:        opts.HTTPClient,
		APIKey:            key,
		BaseURL:           baseURL,
		Model:             opts.Model,
		StreamIdleSeconds: opts.StreamIdleSeconds,
	}), nil
}

// Config is everything NewWith needs. It reads nothing from the environment.
type Config struct {
	// HTTPClient carries the traffic; nil is a plain http.Client. It is
	// copied so that it never follows a redirect, and left as it was.
	HTTPClient *http.Client
	// APIKey is sent as a bearer token.
	APIKey string
	// BaseURL is where the endpoint is served; empty is OpenAI's.
	BaseURL string
	// Model is the one a request names when its options name none; empty is
	// the backend's default.
	Model string
	// Name is what the provider's failures are attributed to; empty is
	// "openai-responses". A gateway profile names itself, so its failures
	// say which gateway.
	Name string
	// StreamIdleSeconds is the idle deadline as the settings spell it
	// (internal/idle).
	StreamIdleSeconds int
}

// NewWith builds the provider over a caller-supplied HTTP client and name, for
// gateway profiles.
func NewWith(cfg Config) *Provider {
	name := cmp.Or(cfg.Name, "openai-responses")
	return &Provider{
		client:   httpclient.NoRedirect(cfg.HTTPClient),
		apiKey:   cfg.APIKey,
		baseURL:  strings.TrimSuffix(cmp.Or(cfg.BaseURL, defaultResponsesBaseURL), "/"),
		model:    cmp.Or(cfg.Model, defaultResponsesModel),
		name:     name,
		Deadline: idle.Of(cfg.StreamIdleSeconds),
		classify: failure.NewClassifier(name, llm.CurrentApp().KeyVars("OPENAI_API_KEY"), cfg.APIKey),
	}
}

func (o *Provider) Name() string { return o.name }

// OffersDecisions answers from the floor, as the chat dialect does: built by
// its own constructor this is OpenAI's endpoint. A gateway profile built over
// it answers from what the profile declares instead (internal/profile).
//
// The plan route offers it for no model. The plan's token is good for
// /v1/responses and /v1/models and nothing else the docs name, and they say
// in so many words that other routes are not permitted by analogy.
func (o *Provider) OffersDecisions(model string) bool {
	if o.route == routeChatGPTPlan {
		return false
	}
	return llmopenai.DecisionsOnFloor(model)
}

// Decide sends one Decisions API request over this provider's client, so a
// gateway profile's headers and rewrites apply to it as they do to a turn.
func (o *Provider) Decide(ctx context.Context, req decision.Request) (decision.Result, error) {
	if o.route == routeChatGPTPlan {
		// Never sent: a caller that skipped OffersDecisions is refused here
		// rather than spending the plan's token on a route it does not cover.
		return decision.Result{}, o.refuse(failure.ClassNotEligible, "", "the Decisions API is not available on a ChatGPT plan")
	}
	if req.Model == "" {
		req.Model = o.model
	}
	return llmopenai.PostDecisions(ctx, o.client, o.baseURL, o.apiKey, o.name, req)
}

// ListModels enumerates the endpoint's catalog. The models endpoint is the
// same one the chat dialects use, so it goes through the shared client —
// except on the plan route, whose catalog is another shape (planModels).
func (o *Provider) ListModels(ctx context.Context) ([]string, error) {
	if o.route == routeChatGPTPlan {
		return o.planModels(ctx)
	}
	models := chatwire.Client{HTTP: o.client, BaseURL: o.baseURL, APIKey: o.apiKey}
	names, err := models.Models(ctx)
	if err != nil {
		return nil, o.classify(err)
	}
	return names, nil
}

// responsesRequest is the wire request. Fields the client does not set are omitted
// rather than sent as zero values: a reasoning model rejects some of them,
// and a profile rule is the place to add back whatever a gateway needs.
type responsesRequest struct {
	Model        string          `json:"model"`
	Input        []responseItem  `json:"input"`
	Instructions string          `json:"instructions,omitempty"`
	Stream       bool            `json:"stream"`
	Store        bool            `json:"store"`
	Tools        []responsesTool `json:"tools,omitempty"`
	ToolChoice   string          `json:"tool_choice,omitempty"`
	Temperature  *float64        `json:"temperature,omitempty"`
	MaxOutput    int             `json:"max_output_tokens,omitempty"`
	// PromptCacheKey keeps otherwise-identical session openings on the same
	// cache shard. Cache options are only accepted by the newer GPT family,
	// so both fields stay absent for every other model.
	PromptCacheKey     string                       `json:"prompt_cache_key,omitempty"`
	PromptCacheOptions *responsesPromptCacheOptions `json:"prompt_cache_options,omitempty"`
	// Include names the parts of the answer that are otherwise left out. It
	// travels with the reasoning object and for the same reason: a model
	// with no reasoning to seal is a model that rejects being asked for it.
	Include []string `json:"include,omitempty"`
	// Reasoning is sent only when the session asked for a level:
	// the Responses API serves non-reasoning models too, and they reject it.
	Reasoning *responsesReasoning `json:"reasoning,omitempty"`
	// Text carries the structured-output format. This API keeps it beside
	// the answer's other text settings rather than in a `response_format`
	// of its own, which is where chat completions puts the same thing.
	Text *responsesText `json:"text,omitempty"`
}

// responsesText and responsesTextFormat are the schema an answer is asked to
// match. Strict is the reason to ask at all: the answer is validated before
// it is sent, and a schema that does not close every object and require
// every key is refused rather than validated loosely.
type responsesText struct {
	Format    responsesTextFormat `json:"format,omitempty"`
	Verbosity string              `json:"verbosity,omitempty"`
}

type responsesPromptCacheOptions struct {
	TTL string `json:"ttl"`
}

type responsesTextFormat struct {
	Type   string          `json:"type"`
	Name   string          `json:"name"`
	Schema json.RawMessage `json:"schema"`
	Strict bool            `json:"strict"`
}

// responsesReasoning is the reasoning object: a named effort, which is the
// whole of what the client sets.
type responsesReasoning struct {
	Effort string `json:"effort,omitempty"`
}

// responseItem is one element of the flat input list: a message, a call the
// assistant made, or the output that call produced.
type responseItem struct {
	Type string `json:"type"`
	// ID is the item's own id, which only a replayed reasoning item carries:
	// the API asks for such an item back as it was handed over, and the id is
	// part of it.
	ID        string            `json:"id,omitempty"`
	Role      string            `json:"role,omitempty"`
	Content   []responseContent `json:"content,omitempty"`
	CallID    string            `json:"call_id,omitempty"`
	Name      string            `json:"name,omitempty"`
	Arguments string            `json:"arguments,omitempty"`
	Output    string            `json:"output,omitempty"`
	// Namespace is the tool group a replayed call was made from, on the one
	// route that groups its tools (shapeForPlan).
	Namespace string `json:"namespace,omitempty"`
	// Summary and EncryptedContent are a reasoning item's two halves. The client
	// asks for no summary, so the readable half goes back as the empty list
	// the item's shape still requires, and the sealed half goes back as it
	// arrived.
	Summary          json.RawMessage `json:"summary,omitempty"`
	EncryptedContent string          `json:"encrypted_content,omitempty"`
}

type responseContent struct {
	Type string `json:"type"`
	Text string `json:"text,omitempty"`
	// The attachment forms: an inline image is a data URL, an inline
	// document is a filename plus the same data URL under another name, and
	// an inline recording is a nested object of its own.
	ImageURL   string              `json:"image_url,omitempty"`
	Filename   string              `json:"filename,omitempty"`
	FileData   string              `json:"file_data,omitempty"`
	InputAudio *responseInputAudio `json:"input_audio,omitempty"`
}

// responseInputAudio is an inline recording. It is the one attachment form on
// this API that is not a data URL: the bytes go in bare base64 with no
// `data:` prefix and no media type in front of them, and the format is named
// beside them as a bare token — `mp3`, not `audio/mpeg`.
type responseInputAudio struct {
	Data   string `json:"data"`
	Format string `json:"format"`
}

// responsesTool is a function tool, or a namespace grouping some. The
// Responses API flattens what chat completions nests under "function".
type responsesTool struct {
	Type        string          `json:"type"`
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parameters,omitempty"`
	// Strict is sent explicitly on every function: the caller's tool schemas are
	// permissive, and strict mode rejects a schema that does not close
	// every object. It is a pointer so that a namespace, which has no
	// schema of its own, carries no such field.
	Strict *bool `json:"strict,omitempty"`
	// Tools is a namespace's functions (shapeForPlan).
	Tools []responsesTool `json:"tools,omitempty"`
}

func (o *Provider) StreamCompletion(ctx context.Context, messages []llm.Message, opts llm.CompletionOpts) (<-chan llm.StreamEvent, error) {
	model := o.model
	if opts.Model != "" {
		model = opts.Model
	}
	if o.route == routeChatGPTPlan {
		if err := o.planAttachments(messages); err != nil {
			return nil, o.classify(err)
		}
	}
	// Fitted to the model: a rung it lacks becomes the highest it has, and
	// a model with no reasoning gets no field.
	effort := opts.Effort.Fit(capability.For(model)).OpenAIEffort()
	// Asking for the sealed thinking and sending it back are one decision. A
	// request that did not ask has nothing sealed to send, and a model with
	// no reasoning refuses a reasoning item outright — which is what a
	// history carried across a switch to such a model would hand it.
	input, instructions := toResponseItems(messages, effort != "")
	req := responsesRequest{
		Model:        model,
		Input:        input,
		Instructions: instructions,
		Stream:       true,
		// The client sends the whole conversation every turn, so there is nothing
		// to gain from server-side retention — with one exception, and it is
		// why the request asks for the sealed reasoning below. The model's
		// own thinking is the one part of a round the harness cannot rebuild
		// from its own history, so what retention would have kept has to come
		// back on the response instead and go out again on the next request.
		Store:       false,
		Temperature: opts.Temperature,
		MaxOutput:   opts.MaxTokens,
	}
	if llmopenai.ResponsesExplicitCache(model) {
		req.PromptCacheKey = responseCacheKey(model, instructions, opts.Tools)
		req.PromptCacheOptions = &responsesPromptCacheOptions{TTL: "30m"}
	}
	// One or the other, never both (llm's provider.go). The tool choice goes with
	// the tools: it is a sentence about calling one, and there is nothing
	// to call on a request that asked for an object instead.
	if schema := opts.SchemaFor(model); schema != nil {
		req.Text = &responsesText{Format: responsesTextFormat{
			Type:   "json_schema",
			Name:   schema.Name,
			Schema: schema.Schema,
			Strict: true,
		}}
	} else {
		req.Tools = toResponsesTools(opts.Tools)
		req.ToolChoice = opts.ToolChoice
	}
	// Auxiliary requests already have a hard response budget. Low verbosity
	// keeps their visible answer proportionate too, without constraining the
	// interactive agent's answer.
	if opts.MaxTokens > 0 && llmopenai.ResponsesExplicitCache(model) {
		if req.Text == nil {
			req.Text = &responsesText{}
		}
		req.Text.Verbosity = "low"
	}
	if effort != "" {
		req.Reasoning = &responsesReasoning{Effort: effort}
		req.Include = []string{includeEncryptedReasoning}
	}
	var rename toolNamer
	if o.route == routeChatGPTPlan {
		rename = shapeForPlan(&req)
	}
	body, err := json.Marshal(req)
	if err != nil {
		return nil, err
	}

	// Everything from here on runs under the idle deadline: the request that
	// opens the stream as well as the stream itself, because an endpoint that
	// accepts the connection and never sends its headers is the first thing
	// there is to time out (internal/idle).
	ctx, watch := o.Guard(ctx)

	resp, bearer, err := o.send(ctx, http.MethodPost, "/responses", body, "text/event-stream")
	classify := o.classifierFor(bearer)
	if err != nil {
		defer watch.Stop()
		return nil, classify(watch.Err(err))
	}
	if resp.StatusCode != http.StatusOK {
		// The deadline is not asked here, and this is the one path where it
		// is not: the endpoint answered with a status, so what refused the
		// request is what the status says and never the wire going quiet.
		defer watch.Stop()
		defer resp.Body.Close()
		return nil, classify(httpError(resp))
	}
	return streamResponses(ctx, resp, classify, watch, rename, bearer), nil
}

// send makes one request with this route's bearer. On the plan route a 401
// is answered once: the source is told which token was refused, and if it
// hands back a different one the same body goes again under it. A source
// that hands back the refused token could not refresh, and the 401 stands
// for the caller to classify. Once is the bound because a second refusal of
// a token minted a moment ago is not something a third attempt fixes, and a
// loop here would be a refresh storm against the sign-in server.
//
// A failure to get a token at all comes back already classified; any other
// error is the transport's, for the caller to classify with its deadline.
//
// The bearer returned is the one the response answers, which after a refresh
// is not the one the call began with; it is for the caller to redact that
// request's failures with (classifierFor) and is not kept.
func (o *Provider) send(ctx context.Context, method, path string, body []byte, accept string) (*http.Response, string, error) {
	bearer, err := o.bearer(ctx, "")
	if err != nil {
		return nil, "", err
	}
	resp, err := o.do(ctx, method, path, body, accept, bearer)
	if err != nil || resp.StatusCode != http.StatusUnauthorized || o.route != routeChatGPTPlan {
		return resp, bearer, err
	}
	next, err := o.bearer(ctx, bearer)
	if err != nil {
		resp.Body.Close()
		return nil, bearer, err
	}
	if next == bearer {
		return resp, bearer, nil
	}
	resp.Body.Close()
	resp, err = o.do(ctx, method, path, body, accept, next)
	return resp, next, err
}

// classifierFor is the classifier for one request that went under bearer. On
// the key route the provider's own is already bound to that key; on the plan
// route the credential is the source's token, which only the request knows,
// so a classifier is bound to it for that request alone.
func (o *Provider) classifierFor(bearer string) func(error) error {
	if o.route != routeChatGPTPlan || bearer == "" {
		return o.classify
	}
	classify := failure.NewClassifier(o.name, chatGPTKeyEnv(), bearer)
	return func(err error) error {
		err = classify(err)
		// The plan's token is not a key a person typed, so no part of it is
		// offered back as one.
		if f, ok := failure.As(err); ok {
			f.KeyTail = ""
		}
		return err
	}
}

// bearer is the token a request goes under: the key on the key route, the
// source's answer on the plan route.
func (o *Provider) bearer(ctx context.Context, refused string) (string, error) {
	if o.route != routeChatGPTPlan {
		return o.apiKey, nil
	}
	tok, err := o.tokens.Token(ctx, refused)
	if err != nil {
		return "", o.tokenFailure(err)
	}
	if tok == "" {
		return "", o.tokenFailure(llm.ErrChatGPTSignedOut)
	}
	return tok, nil
}

// do sends one request. body is re-read from the start on every call, which
// is what lets send repeat a request after a refresh.
func (o *Provider) do(ctx context.Context, method, path string, body []byte, accept, bearer string) (*http.Response, error) {
	var reader io.Reader
	if body != nil {
		reader = bytes.NewReader(body)
	}
	httpReq, err := http.NewRequestWithContext(ctx, method, o.baseURL+path, reader)
	if err != nil {
		return nil, err
	}
	if body != nil {
		httpReq.Header.Set("Content-Type", "application/json")
	}
	httpReq.Header.Set("Accept", accept)
	if bearer != "" {
		httpReq.Header.Set("Authorization", "Bearer "+bearer)
	}
	return o.client.Do(httpReq)
}

// responseCacheKey is stable for every request with the same fixed opening,
// while keeping user turns out of the key. Matching content remains the
// provider's job; this key only improves routing to the matching cache shard.
func responseCacheKey(model, instructions string, tools []llm.Tool) string {
	h := sha256.New()
	_, _ = h.Write([]byte(model))
	_, _ = h.Write([]byte{0})
	_, _ = h.Write([]byte(instructions))
	for _, tool := range tools {
		_, _ = h.Write([]byte{0})
		_, _ = h.Write([]byte(tool.Name))
		_, _ = h.Write([]byte{0})
		_, _ = h.Write([]byte(tool.Description))
		_, _ = h.Write([]byte{0})
		_, _ = h.Write(tool.Parameters)
	}
	return fmt.Sprintf("%s-%x", llm.CurrentApp().Name, h.Sum(nil)[:16])
}

// toResponseItems flattens the caller's messages into the Responses input list,
// lifting the system prompt into `instructions` where the API expects it.
// replayReasoning says whether the assistant turns' thinking goes back with
// them, which is the caller's judgement because it depends on the model
// rather than on the conversation.
func toResponseItems(messages []llm.Message, replayReasoning bool) ([]responseItem, string) {
	var items []responseItem
	var instructions []string
	replay := llm.ReplayFrom(messages)
	for i, m := range messages {
		switch m.Role {
		case llm.RoleSystem:
			if m.Content != "" {
				instructions = append(instructions, m.Content)
			}
		case llm.RoleUser:
			content := responsesAttachmentContent(m.Attachments)
			if m.Content != "" || len(content) == 0 {
				content = append(content, responseContent{Type: "input_text", Text: m.Content})
			}
			items = append(items, responseItem{
				Type:    "message",
				Role:    string(llm.RoleUser),
				Content: content,
			})
		case llm.RoleAssistant:
			// Thinking leads the turn, in the order and the form it arrived.
			// Nothing here refuses a request that dropped it, which is what
			// makes it easy to drop: the model derives the plan behind its
			// own calls again, every round, from the tool results alone.
			// So only the current chain's goes back — this API's own
			// guidance is the reasoning items since the last user message
			// and no more, and outside its newest models an earlier turn's
			// is not rendered into the sample at all (llm's reasoning.go).
			if replayReasoning && i >= replay {
				for _, r := range m.Reasoning {
					// Both halves or nothing. A block missing either is one
					// another dialect produced — a session that changed
					// provider mid-conversation carries its old thinking
					// with it — and sending it describes an item this
					// endpoint never issued.
					if r.Signature == "" || r.Redacted == "" {
						continue
					}
					items = append(items, responseItem{
						Type:             "reasoning",
						ID:               r.Signature,
						Summary:          json.RawMessage("[]"),
						EncryptedContent: r.Redacted,
					})
				}
			}
			if m.Content != "" {
				items = append(items, responseItem{
					Type:    "message",
					Role:    string(llm.RoleAssistant),
					Content: []responseContent{{Type: "output_text", Text: m.Content}},
				})
			}
			// A call and its output are separate items here, tied by call_id
			// rather than by nesting.
			for _, tc := range m.ToolCalls {
				items = append(items, responseItem{
					Type:      "function_call",
					CallID:    tc.ID,
					Name:      tc.Name,
					Arguments: tc.Arguments,
				})
			}
		case llm.RoleTool:
			items = append(items, responseItem{
				Type:   "function_call_output",
				CallID: m.ToolCallID,
				Output: m.Content,
			})
		}
	}
	return items, strings.Join(instructions, "\n\n")
}

// responsesAttachmentContent renders attachments as Responses input parts.
// This API takes an image, a document and a recording inline, so text
// attachments use the shared text form — and so does a recording in either of
// the formats the audio part does not name. Each is led by its label as an
// input_text part.
func responsesAttachmentContent(atts []attachment.Attachment) []responseContent {
	var out []responseContent
	for _, a := range atts {
		out = append(out, responseContent{Type: "input_text", Text: a.Label()})
		switch a.Kind {
		case attachment.Image:
			out = append(out, responseContent{Type: "input_image", ImageURL: a.DataURL()})
		case attachment.Document:
			out = append(out, responseContent{
				Type:     "input_file",
				Filename: a.Name,
				FileData: a.DataURL(),
			})
		case attachment.Audio:
			if format, ok := openAIAudioFormat(a.MediaType); ok {
				out = append(out, responseContent{
					Type:       "input_audio",
					InputAudio: &responseInputAudio{Data: a.Base64(), Format: format},
				})
			} else {
				out = append(out, responseContent{Type: "input_text", Text: a.AsText()})
			}
		default:
			out = append(out, responseContent{Type: "input_text", Text: a.AsText()})
		}
	}
	return out
}

// openAIAudioFormat is the token OpenAI's inline audio part names a format
// by, and whether the format is one of the two that part takes: MP3 and WAV.
// An AIFF or an Ogg goes as the fallback note instead. The field is an
// enumeration, so a third value is a 400 on the whole request rather than a
// part the model quietly skips, and a turn lost to a voice memo is worse than
// a voice memo the model is told about in words.
func openAIAudioFormat(mediaType string) (string, bool) {
	switch mediaType {
	case "audio/mpeg":
		return "mp3", true
	case "audio/wav":
		return "wav", true
	}
	return "", false
}

func toResponsesTools(tools []llm.Tool) []responsesTool {
	if len(tools) == 0 {
		return nil
	}
	out := make([]responsesTool, len(tools))
	notStrict := false
	for i, t := range tools {
		out[i] = responsesTool{
			Type:        "function",
			Name:        t.Name,
			Description: t.Description,
			Parameters:  t.Parameters,
			Strict:      &notStrict,
		}
	}
	return out
}

func init() {
	llm.RegisterBuiltin("openai-responses", func(opts llm.ResolveOpts) (llm.Provider, error) {
		return New(opts)
	})
	llm.RegisterDefaults("openai-responses", llm.ProviderDefaults{
		Model:      defaultResponsesModel,
		BaseURL:    defaultResponsesBaseURL,
		CheapModel: cheapResponsesModel,
	})
	decision.Register("openai-responses", llmopenai.DecisionsOnFloor)
	// The Responses API serves the reasoning families; the chat-completions
	// models are reachable through it too.
	catalog.Register("openai-responses", []string{
		"gpt-5.6",
		"gpt-5.5",
		"gpt-5.4",
		"gpt-5.4-mini",
		"gpt-5.4-nano",
		"gpt-4.1",
		"o3",
	})

	// The ChatGPT plan is its own provider name over this wire code rather
	// than a mode of the one above, because the name is what every surface
	// already keys on and what only the person's own switch changes: moving
	// billing between the plan and a key is a provider switch, never a
	// fallback taken on their behalf.
	llm.RegisterBuiltin(chatGPTName, func(opts llm.ResolveOpts) (llm.Provider, error) {
		return NewChatGPT(opts)
	})
	llm.RegisterDefaults(chatGPTName, llm.ProviderDefaults{
		Model:      defaultResponsesModel,
		BaseURL:    defaultResponsesBaseURL,
		CheapModel: cheapResponsesModel,
	})
	decision.Register(chatGPTName, func(string) bool { return false })
}
