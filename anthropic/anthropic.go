package anthropic

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"os"
	"strings"

	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/attachment"
	"github.com/rfizzle/llm/cache"
	"github.com/rfizzle/llm/capability"
	"github.com/rfizzle/llm/catalog"
	"github.com/rfizzle/llm/effort"
	"github.com/rfizzle/llm/failure"
	"github.com/rfizzle/llm/internal/idle"
)

const defaultAnthropicModel = "claude-opus-5"

// cheapAnthropicModel is the small model the session's bounded calls run
// on. Haiku is the family's judgement-sized model: it reads the same
// evidence the frontier model would and costs a fraction of it.
const cheapAnthropicModel = "claude-haiku-4-5-20251001"

// Streaming requests can afford a generous output ceiling — billing is by
// actual usage and streaming avoids HTTP timeouts.
const defaultAnthropicMaxTokens = 64000

// anthropicAnswerFloor is the output the thinking budget may not eat: the
// budget shares max_tokens with the reply, and a session that has capped its
// output should still get an answer under whatever cap it chose.
const anthropicAnswerFloor = 4096

// defaultAnthropicBaseURL is where the Messages API is served.
const defaultAnthropicBaseURL = "https://api.anthropic.com"

// anthropicVersion is the API revision this backend's request and stream
// shapes are written against. The API takes it as a header on every call.
const anthropicVersion = "2023-06-01"

// messagesPath is the Messages endpoint, under the base URL.
const messagesPath = "/v1/messages"

type Provider struct {
	client  *http.Client
	apiKey  string
	baseURL string
	model   string
	// cacheTTL is how long the request's fixed head is cached for
	// (llm/cache).
	cacheTTL cache.TTL
	// Deadline ends a turn whose stream stops writing (internal/idle).
	idle.Deadline
	classify func(error) error
}

// Config is everything NewWith needs. It reads nothing from the environment.
type Config struct {
	// HTTPClient carries the traffic; nil is a plain http.Client.
	HTTPClient *http.Client
	// APIKey is sent as x-api-key; empty sends no such header, which is a
	// gateway profile that authenticates some other way.
	APIKey string
	// BaseURL is where the API is served; empty is Anthropic's own.
	BaseURL string
	// Model is the one a request names when its options name none; empty is
	// the backend's default.
	Model string
	// Name is what the provider's failures are attributed to; empty is
	// "anthropic". A gateway profile speaking the Messages API names itself,
	// so its failures say which gateway and not that Anthropic refused.
	Name string
	// CacheTTL is the session's configured lifetime as it was written, empty
	// for the default (llm/cache).
	CacheTTL string
	// StreamIdleSeconds is the idle deadline as the settings spell it
	// (internal/idle).
	StreamIdleSeconds int
}

// New resolves the key and the address the way the other backends do: what the
// caller passed, then the app's variables, then the vendor's own, then the
// config file.
func New(opts llm.ResolveOpts) (*Provider, error) {
	key := cmp.Or(opts.APIKey, os.Getenv(llm.CurrentApp().APIKeyVar()), os.Getenv("ANTHROPIC_API_KEY"), opts.ConfigAPIKey)
	if key == "" {
		return nil, fmt.Errorf("%s is not set", llm.CurrentApp().KeyVars("ANTHROPIC_API_KEY"))
	}

	return NewWith(Config{
		HTTPClient:        opts.HTTPClient,
		APIKey:            key,
		BaseURL:           cmp.Or(opts.BaseURL, os.Getenv("ANTHROPIC_BASE_URL"), opts.ConfigBaseURL),
		Model:             opts.Model,
		CacheTTL:          opts.CacheTTL,
		StreamIdleSeconds: opts.StreamIdleSeconds,
	}), nil
}

// NewWith builds a provider from a Config, for gateway profiles
// (internal/profile) that supply their own base URL, auth and HTTP transport.
//
// A profile route reaches the API over the same markers the direct path
// uses, so the session's cache lifetime travels in the Config: a lifetime
// honoured on one path and hardcoded on the other made the same session's
// opening expire at different times depending on which address it was pointed
// at (llm/cache).
func NewWith(cfg Config) *Provider {
	name := cmp.Or(cfg.Name, "anthropic")
	return &Provider{
		client:   cmp.Or(cfg.HTTPClient, &http.Client{}),
		apiKey:   cfg.APIKey,
		baseURL:  strings.TrimRight(cmp.Or(cfg.BaseURL, defaultAnthropicBaseURL), "/"),
		model:    cmp.Or(cfg.Model, defaultAnthropicModel),
		cacheTTL: cache.TTLOrDefault(cfg.CacheTTL),
		Deadline: idle.Of(cfg.StreamIdleSeconds),
		classify: failure.NewClassifier(name, llm.CurrentApp().KeyVars("ANTHROPIC_API_KEY"), cfg.APIKey),
	}
}

func (a *Provider) Name() string { return "anthropic" }

// applyAnthropicThinking puts the session's level on the request in the
// shape this model takes. The current generation takes a named effort under
// adaptive thinking; the older one takes a token budget, which has to leave
// the reply room to exist, so it is clamped to the output ceiling less a
// floor for the answer itself, and a ceiling too small for the API's minimum
// budget asks for no thinking rather than sending a request the API will
// refuse. Off sends nothing either way — on a model that always thinks that
// is its own default, which is the most "off" it has.
func applyAnthropicThinking(req *messagesRequest, effort effort.Level, model string, maxTokens int) {
	caps := capability.For(model)
	effort = effort.Fit(caps)
	if !effort.On() {
		return
	}
	if caps.Adaptive || !caps.Known {
		req.Thinking = &thinkingConfig{Type: "adaptive"}
		// The one field, not the whole object: the output configuration
		// also carries the schema an answer is asked to match, and
		// assigning over it would drop whichever of the two was set first.
		req.OutputConfig.Effort = effort.String()
		return
	}
	// A ceiling with no room left under the answer floor asks for no
	// thinking at all. The subtraction has to be guarded rather than handed
	// to the budget: a ceiling of zero means "no ceiling" there, which is
	// what Gemini passes, so a negative or exactly-zero remainder would sail
	// through as an unbounded budget and go out larger than max_tokens — a
	// request the Messages API refuses outright.
	room := maxTokens - anthropicAnswerFloor
	if room <= 0 {
		return
	}
	if budget := effort.ThinkingBudget(room); budget > 0 {
		req.Thinking = &thinkingConfig{Type: "enabled", BudgetTokens: budget}
	}
}

func (a *Provider) StreamCompletion(ctx context.Context, messages []llm.Message, opts llm.CompletionOpts) (<-chan llm.StreamEvent, error) {
	model := a.model
	if opts.Model != "" {
		model = opts.Model
	}

	maxTokens := opts.MaxTokens
	if maxTokens <= 0 {
		maxTokens = defaultAnthropicMaxTokens
	}

	req := &messagesRequest{
		Model:     model,
		MaxTokens: maxTokens,
		Stream:    true,
	}

	applyAnthropicThinking(req, opts.Effort, model, maxTokens)

	system, converted := toAnthropicMessages(messages)
	if system != "" {
		req.System = []textBlock{*newTextBlock(system)}
	}
	req.Messages = converted

	// One or the other, never both (llm's provider.go). Here the schema joins the
	// effort in the output configuration rather than displacing it.
	if schema := opts.SchemaFor(model); schema != nil {
		req.OutputConfig.Format = anthropicOutputFormat(schema.Schema)
	} else if len(opts.Tools) > 0 {
		req.Tools = toAnthropicTools(opts.Tools)
		if choice, ok := toAnthropicToolChoice(opts.ToolChoice); ok {
			req.ToolChoice = choice
		}
	}

	// Last, so the markers land on the request as it will actually be sent:
	// the head is only stable once the tools and the system prompt are both
	// on it (cache.go).
	markAnthropicCache(req, a.cacheTTL)

	// The stream runs under its own idle deadline, so a gateway that
	// answered and then stopped writing ends the turn instead of holding it
	// (internal/idle).
	ctx, watch := a.Guard(ctx)

	ch := make(chan llm.StreamEvent)
	go func() {
		defer close(ch)
		defer watch.Stop()
		a.stream(ctx, watch, req, ch)
	}()

	return ch, nil
}

// stream sends one request and turns the reply into events on ch, ending in
// exactly one with Done set. A failure at any point, the request's own
// included, arrives that way and not as an error from StreamCompletion.
func (a *Provider) stream(ctx context.Context, watch *idle.Watch, req *messagesRequest, ch chan<- llm.StreamEvent) {
	acc := &accumulator{}
	fail := func(err error) {
		// The blocks the model had finished travel with the failure, so a
		// dropped stream can be continued rather than only re-asked.
		ch <- llm.StreamEvent{
			ToolCalls: llm.CompletedToolCalls(acc.toolCalls()),
			Reasoning: acc.reasoning(),
			Err:       a.classify(watch.Err(err)),
			Done:      true,
		}
	}

	resp, err := a.send(ctx, req)
	if err != nil {
		fail(err)
		return
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		fail(httpError(resp))
		return
	}

	requestID := resp.Header.Get("request-id")
	// Every line pushes the idle deadline forward, including the blank
	// separators and the comments this reader has no use for: what it watches
	// for is silence on the wire (internal/idle).
	sse := newSSEReader(resp.Body, watch.Alive)
	for {
		frame, ok := sse.next()
		if !ok {
			break
		}
		// A gateway holds a quiet stream open with a comment or a ping, and
		// each reaches the caller as an event that carries nothing
		// (StreamEvent.Keepalive).
		if frame.comment {
			ch <- llm.StreamEvent{Keepalive: true}
			continue
		}
		name, event, err := decodeEvent(frame)
		if err != nil {
			fail(err)
			return
		}
		switch name {
		case "":
			continue
		case "ping":
			ch <- llm.StreamEvent{Keepalive: true}
			continue
		case "error":
			fail(streamError(event.Error, requestID))
			return
		}
		progress, err := acc.apply(name, event)
		if err != nil {
			fail(err)
			return
		}
		if progress.text != "" {
			ch <- llm.StreamEvent{Token: progress.text}
		}
		if progress.arguments != "" {
			// A tool call's arguments as the model writes them. The id is the
			// one the block was opened with: this dialect names a block once,
			// when it starts, and every fragment after that carries only the
			// JSON.
			ch <- llm.StreamEvent{ToolCallDelta: &llm.ToolCallDelta{ID: progress.toolID, Arguments: progress.arguments}}
		}
		if progress.thinking != "" {
			// The thinking as it is written. The signed block the next
			// request needs is read off the accumulation at the end — this
			// is the same text a frame early, so the screen can show the
			// model thinking rather than a spinner.
			ch <- llm.StreamEvent{Thinking: progress.thinking}
		}
	}

	// A cancelled stream can end without an error of its own, so the
	// deadline is asked before the round is called finished.
	if err := watch.Err(sse.err()); err != nil {
		fail(err)
		return
	}

	if acc.stopReason == "refusal" {
		ch <- llm.StreamEvent{Err: a.classify(errors.New(anthropicRefusal(acc.details))), Done: true}
		return
	}

	stop := anthropicStop(acc.stopReason)
	calls := acc.toolCalls()
	if stop == llm.StopLength {
		// A reply cut at the ceiling may have stopped in the middle of
		// writing a call, and this dialect needs its own reading of what
		// survived that.
		calls = anthropicWholeCalls(acc)
	}
	ch <- llm.StreamEvent{
		ToolCalls: calls,
		Reasoning: acc.reasoning(),
		Usage:     anthropicUsage(acc.usage),
		Stop:      stop,
		Done:      true,
	}
}

// send posts the request and returns the response, whatever its status.
func (a *Provider) send(ctx context.Context, req *messagesRequest) (*http.Response, error) {
	body, err := json.Marshal(req)
	if err != nil {
		return nil, err
	}
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, a.baseURL+messagesPath, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	httpReq.Header.Set("Content-Type", "application/json")
	httpReq.Header.Set("Accept", "text/event-stream")
	httpReq.Header.Set("anthropic-version", anthropicVersion)
	if a.apiKey != "" {
		httpReq.Header.Set("x-api-key", a.apiKey)
	}
	return a.client.Do(httpReq)
}

// anthropicUsage is the round's usage in Usage's terms. InputTokens here
// counts only what was read fresh — this dialect reports the cached parts
// beside it rather than inside it. Usage promises a prompt count that already
// contains them, so the sum is made here and not left to every reader of the
// ledger.
//
// Which fields were present is read off whether the body carried them,
// because a zero the provider sent and a field it left out are different
// answers about the cache.
func anthropicUsage(u usage) *llm.Usage {
	cached := valueOf(u.CacheReadInputTokens)
	created := valueOf(u.CacheCreationInputTokens)
	usage := &llm.Usage{
		PromptTokens:        valueOf(u.InputTokens) + cached + created,
		CompletionTokens:    valueOf(u.OutputTokens),
		CachedTokens:        cached,
		CacheCreationTokens: created,
	}
	if c := u.CacheCreation; c != nil {
		usage.CacheCreation5m = c.Ephemeral5m
		usage.CacheCreation1h = c.Ephemeral1h
	}
	if u.CacheReadInputTokens != nil || cached > 0 {
		usage.Reports |= cache.FieldRead
	}
	if u.CacheCreationInputTokens != nil || created > 0 {
		usage.Reports |= cache.FieldCreation
	}
	if u.CacheCreation != nil || usage.CacheCreation5m+usage.CacheCreation1h > 0 {
		usage.Reports |= cache.FieldLease
	}
	return usage
}

// valueOf is a count the API may have left out, which reads as zero.
func valueOf(n *int) int {
	if n == nil {
		return 0
	}
	return *n
}

// anthropicStop maps this dialect's stop reason onto the caller's closed set. The
// three it names that the set does not — a stop sequence, a paused turn, a
// conversation past the model's window — are endings nothing above acts on
// differently; the last of them arrives as a classified failure rather than
// as a reply on every path that can reach it.
//
// The empty reason is a stream that ended before the delta carrying it, which
// is every stream that broke — and those come back as failures, not as this.
func anthropicStop(reason string) llm.StopReason {
	switch reason {
	case "end_turn", "":
		return llm.StopEnd
	case "tool_use":
		return llm.StopTool
	case "max_tokens":
		return llm.StopLength
	case "refusal":
		return llm.StopRefusal
	default:
		return llm.StopOther
	}
}

// anthropicWholeCalls is the tool calls a reply cut off at the model's output
// ceiling may still be acted on: the ones whose arguments the model finished
// writing.
//
// It cannot be CompletedToolCalls, and that is the trap. A cut-off argument
// string reads as `{}` — a valid JSON object and indistinguishable from a call
// that genuinely takes no arguments. Handed that, the filter every other
// dialect uses passes a `write_file` with no path as a request the model made.
// So the fragments are judged as they arrived instead: a block that received
// argument bytes that do not parse is a call the ceiling landed inside of, and
// it is dropped.
func anthropicWholeCalls(acc *accumulator) []llm.ToolCall {
	var calls []llm.ToolCall
	for _, b := range acc.blocks {
		if b.typ != "tool_use" {
			continue
		}
		if b.input.Len() > 0 && !llm.WholeArguments(b.input.String()) {
			continue
		}
		calls = append(calls, llm.ToolCall{ID: b.id, Name: b.name, Arguments: b.arguments()})
	}
	return llm.CompletedToolCalls(calls)
}

// toAnthropicMessages converts the neutral message history to Anthropic's
// shape: system content moves to the top-level system prompt, and consecutive
// tool results merge into a single user turn (required for parallel tool
// use).
func toAnthropicMessages(messages []llm.Message) (system string, out []message) {
	var systemParts []string
	var pendingToolResults []contentBlock
	replay := llm.ReplayFrom(messages)

	flushToolResults := func() {
		if len(pendingToolResults) > 0 {
			out = append(out, message{Role: "user", Content: pendingToolResults})
			pendingToolResults = nil
		}
	}

	for i, msg := range messages {
		switch msg.Role {
		case llm.RoleSystem:
			systemParts = append(systemParts, msg.Content)
		case llm.RoleUser:
			flushToolResults()
			// Attachments lead the message: the Messages API reads an image
			// better when the sentence about it comes after.
			blocks := anthropicAttachmentBlocks(msg.Attachments)
			if msg.Content != "" || len(blocks) == 0 {
				blocks = append(blocks, newTextBlock(msg.Content))
			}
			out = append(out, message{Role: "user", Content: blocks})
		case llm.RoleAssistant:
			flushToolResults()
			var blocks []contentBlock
			// Thinking leads the turn, in the order and the form it arrived:
			// with extended thinking on, the API rejects an assistant turn
			// that requested tools and dropped the reasoning behind them.
			//
			// Only the current chain's thinking goes back. What came before
			// it is dropped from the front of the history, oldest first,
			// because this dialect keeps prior turns' thinking in context
			// and bills it as input for as long as the session runs
			// (llm's reasoning.go).
			if i >= replay {
				for _, r := range msg.Reasoning {
					if r.Redacted != "" {
						blocks = append(blocks, &redactedThinkingBlock{Type: "redacted_thinking", Data: r.Redacted})
						continue
					}
					if r.Signature != "" {
						blocks = append(blocks, &thinkingBlock{Type: "thinking", Thinking: r.Text, Signature: r.Signature})
					}
				}
			}
			if msg.Content != "" {
				blocks = append(blocks, newTextBlock(msg.Content))
			}
			for _, tc := range msg.ToolCalls {
				blocks = append(blocks, newToolUseBlock(tc.ID, tc.Name, tc.Arguments))
			}
			if len(blocks) > 0 {
				out = append(out, message{Role: "assistant", Content: blocks})
			}
		case llm.RoleTool:
			isError := strings.HasPrefix(msg.Content, "error:")
			pendingToolResults = append(pendingToolResults,
				anthropicToolResult(msg.ToolCallID, msg.Content, isError, msg.Attachments))
		}
	}
	flushToolResults()

	return strings.Join(systemParts, "\n\n"), out
}

// anthropicToolResult builds one tool_result block. A result that found an
// image carries it inside the block, after the text: the Messages API lets a
// tool answer with a picture, and a reader that landed on a PNG has nothing
// else worth saying. Attachments this dialect cannot take are dropped rather
// than described — the tool's own text already says what the file was, and
// repeating it as a note would say it twice.
//
// A result with no words has no text block: the API refuses an empty one, and
// a result with nothing at all is sent with no content, which it takes.
func anthropicToolResult(id, content string, isError bool, atts []attachment.Attachment) *toolResultBlock {
	block := &toolResultBlock{Type: "tool_result", ToolUseID: id, IsError: isError}
	if content != "" {
		block.Content = append(block.Content, newTextBlock(content))
	}
	for _, a := range atts {
		if a.Kind != attachment.Image {
			continue
		}
		block.Content = append(block.Content, newImageBlock(a.MediaType, a.Base64()))
	}
	return block
}

// anthropicAttachmentBlocks carries a user message's attachments as native
// blocks. Images and PDFs the API takes inline; everything else falls back to
// the shared text form, which is also what a text attachment always is. Each
// is led by its label, a text block of its own, which is the Messages API's
// guidance for several pictures in one message.
func anthropicAttachmentBlocks(atts []attachment.Attachment) []contentBlock {
	var blocks []contentBlock
	for _, a := range atts {
		blocks = append(blocks, newTextBlock(a.Label()))
		switch {
		case a.Kind == attachment.Image:
			blocks = append(blocks, newImageBlock(a.MediaType, a.Base64()))
		case a.Kind == attachment.Document && a.MediaType == "application/pdf":
			blocks = append(blocks, newPDFBlock(a.Base64()))
		default:
			blocks = append(blocks, newTextBlock(a.AsText()))
		}
	}
	return blocks
}

func toAnthropicTools(tools []llm.Tool) []tool {
	out := make([]tool, 0, len(tools))
	for _, t := range tools {
		out = append(out, tool{
			Name:        t.Name,
			Description: t.Description,
			InputSchema: anthropicInputSchema(t.Parameters),
		})
	}
	return out
}

// anthropicInputSchema puts a tool's schema on the request as it was
// written.
//
// Rebuilding it from properties and required drops everything else a schema
// can carry: the $defs a nested shape is factored into and the $ref that
// reaches them, enums, additionalProperties, a description on the schema
// itself. The model is then described a tool whose arguments are looser than
// the ones that will be validated, and the failure is arguments that do not
// fit, from a model that was told they would.
//
// So every top-level key travels as written, and the one the API requires —
// the "object" type — is added only where the schema names none. Anything
// that is not an object is replaced by the bare object schema.
func anthropicInputSchema(raw json.RawMessage) map[string]json.RawMessage {
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(raw, &fields); err != nil || fields == nil {
		fields = map[string]json.RawMessage{}
	}
	if _, ok := fields["type"]; !ok {
		fields["type"] = json.RawMessage(`"object"`)
	}
	return fields
}

// anthropicOutputFormat puts the schema an answer must match on the request
// as it was written, for the same reason anthropicInputSchema does it for a
// tool: rebuilding a schema from the keys a struct has fields for drops the
// rest of it, and the model is then promised a shape looser than the one it
// will be validated against. Anything that is not an object is refused
// before it gets here (llm's provider.go), and sending no format is the safer
// answer if it ever does.
func anthropicOutputFormat(raw json.RawMessage) *outputFormat {
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(raw, &fields); err != nil || fields == nil {
		return nil
	}
	return &outputFormat{Type: "json_schema", Schema: fields}
}

// toAnthropicToolChoice renders what the request says about calling a tool,
// and reports whether there is anything to send. Anything else — the empty
// string most of all — sends no field, which is this dialect's own auto.
//
// Sending none rather than dropping the tools is what keeps a request that
// wants prose from costing the cached prefix: the tools sit in front of the
// system prompt in what the API hashes, so a request without them shares no
// prefix with the session's other requests and rebuilds the whole head. The
// choice itself is not part of that prefix (llm/cache).
func toAnthropicToolChoice(choice string) (*toolChoice, bool) {
	switch choice {
	case llm.ToolChoiceAuto:
		return &toolChoice{Type: "auto"}, true
	case llm.ToolChoiceNone:
		return &toolChoice{Type: "none"}, true
	}
	return nil, false
}

// anthropicRefusal is what a declined request says. The dialect carries a
// policy category and a human-readable explanation beside the stop reason,
// and a fixed sentence in their place tells the reader only that something
// was refused — which is the one thing the failure already told them. Either
// part can be absent, and on a refusal from an older model both are.
func anthropicRefusal(details stopDetails) string {
	msg := "request was declined by the model's safety system"
	if details.Category != "" {
		msg += " (" + details.Category + ")"
	}
	if details.Explanation != "" {
		msg += ": " + details.Explanation
	}
	return msg
}

func init() {
	llm.RegisterBuiltin("anthropic", func(opts llm.ResolveOpts) (llm.Provider, error) {
		return New(opts)
	})
	llm.RegisterDefaults("anthropic", llm.ProviderDefaults{
		Model:      defaultAnthropicModel,
		CheapModel: cheapAnthropicModel,
	})
	catalog.Register("anthropic", []string{
		"claude-fable-5-1",
		"claude-opus-5",
		"claude-sonnet-5",
		"claude-opus-4-8",
		"claude-opus-4-7",
		"claude-haiku-4-5",
	})
}
