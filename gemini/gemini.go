package gemini

import (
	"bytes"
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/attachment"
	"github.com/rfizzle/llm/cache"
	"github.com/rfizzle/llm/capability"
	"github.com/rfizzle/llm/catalog"
	llmeffort "github.com/rfizzle/llm/effort"
	"github.com/rfizzle/llm/failure"
	"github.com/rfizzle/llm/internal/httpclient"
	"github.com/rfizzle/llm/internal/idle"
	"github.com/rfizzle/llm/internal/sse"
)

const defaultGeminiModel = "gemini-2.5-flash"

// cheapGeminiModel is the small model the bounded calls run on: the
// current flash, which is the tier below every pro model a session is
// likely to be on.
const cheapGeminiModel = "gemini-3.7-flash"

// defaultGeminiBaseURL is where the Gemini API is served.
const defaultGeminiBaseURL = "https://generativelanguage.googleapis.com"

// apiVersion is the revision of the API this backend's request and stream
// shapes are written against. It is the first segment of every path.
const apiVersion = "v1beta"

type Provider struct {
	client  *http.Client
	apiKey  string
	baseURL string
	model   string
	cache   *geminiContextCache
	// dropSignatures is ResolveOpts.DropThoughtSignatures.
	dropSignatures bool
	// Deadline ends a turn whose stream stops writing (internal/idle).
	idle.Deadline
	classify func(error) error
}

// New resolves the key and the address the way the other backends do: what the
// caller passed, then the app's variables, then the vendor's own, then the
// config file.
func New(opts llm.ResolveOpts) (*Provider, error) {
	key := cmp.Or(opts.APIKey, os.Getenv(llm.CurrentApp().APIKeyVar()), os.Getenv("GEMINI_API_KEY"), opts.ConfigAPIKey)
	if key == "" {
		return nil, fmt.Errorf("%s is not set", llm.CurrentApp().KeyVars("GEMINI_API_KEY"))
	}

	p := &Provider{
		client:   httpclient.NoRedirect(opts.HTTPClient),
		apiKey:   key,
		baseURL:  strings.TrimRight(cmp.Or(opts.BaseURL, os.Getenv("GOOGLE_GEMINI_BASE_URL"), opts.ConfigBaseURL, defaultGeminiBaseURL), "/"),
		model:    cmp.Or(opts.Model, defaultGeminiModel),
		Deadline: idle.Of(opts.StreamIdleSeconds),
		classify: failure.NewClassifier("gemini", llm.CurrentApp().KeyVars("GEMINI_API_KEY"), key),
	}
	p.dropSignatures = opts.DropThoughtSignatures
	p.cache = newGeminiContextCache(cacheTTLDuration(cache.TTLOrDefault(opts.CacheTTL)), p.createCache)
	return p, nil
}

func (g *Provider) Name() string { return "gemini" }

func (g *Provider) StreamCompletion(ctx context.Context, messages []llm.Message, opts llm.CompletionOpts) (<-chan llm.StreamEvent, error) {
	model := g.model
	if opts.Model != "" {
		model = opts.Model
	}

	contents, systemInstruction := toGeminiContents(messages)
	if g.dropSignatures {
		contents = withoutSignatures(contents, model)
	}

	req := &generateRequest{
		Contents:          contents,
		SystemInstruction: systemInstruction,
	}
	if opts.Temperature != nil {
		t := float32(*opts.Temperature)
		req.GenerationConfig.Temperature = &t
	}
	if opts.MaxTokens > 0 {
		req.GenerationConfig.MaxOutputTokens = opts.MaxTokens
	}
	req.GenerationConfig.ThinkingConfig = geminiThinkingConfig(opts.Effort, model)
	applyGeminiRequestShape(req, opts, model)
	if g.cache != nil {
		// Gemini's explicit cache holds the invariant head apart from the
		// growing conversation. Once it is named on the request, repeating
		// any of those fields is invalid rather than redundant.
		g.cache.apply(ctx, model, req)
	}

	// The stream runs under its own idle deadline, so a gateway that
	// answered and then stopped writing ends the turn instead of holding it
	// (internal/idle).
	ctx, watch := g.Guard(ctx)

	ch := make(chan llm.StreamEvent)
	go func() {
		defer close(ch)
		defer watch.Stop()
		g.stream(ctx, watch, model, req, ch)
	}()

	return ch, nil
}

// stream sends one request and turns the reply into events on ch, ending in
// exactly one with Done set. A failure at any point, the request's own
// included, arrives that way and not as an error from StreamCompletion.
func (g *Provider) stream(ctx context.Context, watch *idle.Watch, model string, req *generateRequest, ch chan<- llm.StreamEvent) {
	acc := &accumulator{dropSignatures: g.dropSignatures}
	send := idle.NewSender(ctx, ch, watch.Grace()).Send
	fail := func(err error) {
		// The function calls already delivered travel with the failure, so a
		// dropped stream can be continued.
		send(llm.StreamEvent{
			ToolCalls: llm.CompletedToolCalls(acc.calls),
			Reasoning: acc.reasoning,
			Err:       g.classify(watch.Err(err)),
			Done:      true,
		})
	}

	resp, err := g.send(ctx, model, req)
	if err != nil {
		fail(err)
		return
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		fail(httpError(resp))
		return
	}

	// Every line pushes the idle deadline forward, including the blank
	// separators and the comments this reader has no use for: what it watches
	// for is silence on the wire (internal/idle).
	began := sse.NewHead(g.apiKey)
	body := sse.NewLineReader(io.TeeReader(resp.Body, began), watch.Alive)
	for {
		frame, ok := body.Next()
		if !ok {
			break
		}
		// A gateway holds a quiet stream open with a comment, and each
		// reaches the caller as an event that carries nothing
		// (StreamEvent.Keepalive).
		if frame.Comment {
			if !send(llm.StreamEvent{Keepalive: true}) {
				return
			}
			continue
		}
		if len(frame.Data) == 0 {
			continue
		}
		var c chunk
		if err := json.Unmarshal(frame.Data, &c); err != nil {
			fail(fmt.Errorf("reading a stream chunk: %w", err))
			return
		}
		if c.Error != nil {
			fail(streamError(c.Error))
			return
		}
		for _, ev := range acc.apply(&c) {
			if !send(ev) {
				return
			}
		}
	}

	// A cancelled stream can end without an error of its own, so the
	// deadline is asked before the round is called finished.
	if err := watch.Err(body.Err()); err != nil {
		fail(err)
		return
	}

	// A reply that carried no chunk was not the stream it was asked for,
	// whatever its status said: a gateway's page and an empty body both end the
	// loop above without an error, and reporting either as an empty answer
	// would be the model saying nothing.
	if !acc.started {
		fail(sse.NotAStream(resp, began, "Gemini API", g.apiKey))
		return
	}

	// A reply the API declined is a failure that says why, as it is on the
	// Messages API, and not a finished reply with nothing in it. Words that
	// streamed before a blocked ending have been delivered; the turn still
	// fails.
	if acc.stop == llm.StopRefusal {
		fail(errors.New(geminiRefusal(acc.declined)))
		return
	}

	calls := acc.calls
	if acc.stop == llm.StopLength {
		// A call the ceiling landed inside of is dropped, the same as on
		// every other dialect. This one delivers a call whole or not at all,
		// so what a truncated round loses here is the part the API never sent
		// rather than half a JSON object — the filter is the same one anyway,
		// because "what survives a cut reply" must not have four answers.
		calls = llm.CompletedToolCalls(calls)
	}
	send(llm.StreamEvent{ToolCalls: calls, Reasoning: acc.reasoning, ContentSignature: encodeSignature(acc.contentSig), Usage: acc.usage, Stop: llm.StopForCalls(acc.stop, calls), Done: true})
}

// send posts the request and returns the response, whatever its status.
func (g *Provider) send(ctx context.Context, model string, req *generateRequest) (*http.Response, error) {
	name, err := modelName(model)
	if err != nil {
		return nil, err
	}
	body, err := json.Marshal(req)
	if err != nil {
		return nil, err
	}
	return g.post(ctx, g.baseURL+"/"+apiVersion+"/"+name+":streamGenerateContent?alt=sse", body, true)
}

// post sends a JSON body to a URL under the key. The key travels in a header
// and never in the address, which ends up in the text of every error that
// quotes it.
func (g *Provider) post(ctx context.Context, url string, body []byte, stream bool) (*http.Response, error) {
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	httpReq.Header.Set("Content-Type", "application/json")
	if stream {
		httpReq.Header.Set("Accept", "text/event-stream")
	}
	httpReq.Header.Set("x-goog-api-key", g.apiKey)
	return g.client.Do(httpReq)
}

// modelName is the model as the API addresses it, which is under models/
// unless the name already says where it lives. The name goes into a URL path,
// so one with anything in it that is not a name — a query, a fragment, a way
// out of the path, a space — is refused rather than sent somewhere else.
func modelName(model string) (string, error) {
	if model == "" || strings.Contains(model, "..") {
		return "", fmt.Errorf("invalid model name %q", model)
	}
	for _, r := range model {
		switch {
		case r >= 'a' && r <= 'z', r >= 'A' && r <= 'Z', r >= '0' && r <= '9', r == '-', r == '_', r == '.', r == '/':
		default:
			return "", fmt.Errorf("invalid model name %q", model)
		}
	}
	if strings.HasPrefix(model, "models/") || strings.HasPrefix(model, "tunedModels/") {
		return model, nil
	}
	return "models/" + model, nil
}

// Gemini charges to create and retain explicit cached content. A small
// instruction is cheaper to send normally, while the caller's system prompt and
// tool catalogue comfortably clear this floor and are reused on every round.
const minGeminiCachedTokens = 4096

type geminiCacheCreate func(context.Context, string, *cacheHead) (*cachedContent, error)

type geminiContextCache struct {
	mu      sync.Mutex
	ttl     time.Duration
	create  geminiCacheCreate
	now     func() time.Time
	entries map[string]geminiCacheEntry
}

type geminiCacheEntry struct {
	name    string
	expires time.Time
}

func newGeminiContextCache(ttl time.Duration, create geminiCacheCreate) *geminiContextCache {
	return &geminiContextCache{
		ttl:     ttl,
		create:  create,
		now:     time.Now,
		entries: make(map[string]geminiCacheEntry),
	}
}

func cacheTTLDuration(ttl cache.TTL) time.Duration {
	if ttl == cache.TTL5m {
		return 5 * time.Minute
	}
	return time.Hour
}

// createCache makes a cached content of a request's head. Any answer but a 200
// that names one is an error, and the caller leaves the request as it is.
func (g *Provider) createCache(ctx context.Context, model string, head *cacheHead) (*cachedContent, error) {
	name, err := modelName(model)
	if err != nil {
		return nil, err
	}
	body, err := json.Marshal(createCacheRequest{
		Model:     name,
		TTL:       fmt.Sprintf("%ds", int64(g.cache.ttl/time.Second)),
		cacheHead: *head,
	})
	if err != nil {
		return nil, err
	}
	// The create runs before the stream's own guard and under the cache's
	// lock, so an endpoint that never answers is cut at the idle deadline
	// (internal/idle) and the request goes uncached, as a failed create does.
	if idle := g.Idle(); idle > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, idle)
		defer cancel()
	}
	resp, err := g.post(ctx, g.baseURL+"/"+apiVersion+"/cachedContents", body, false)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(resp.Body, maxErrorBody))
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("creating the cache: HTTP %d", resp.StatusCode)
	}
	var cached cachedContent
	if err := json.Unmarshal(raw, &cached); err != nil {
		return nil, err
	}
	return &cached, nil
}

// apply replaces the reusable request head with its cached-content name. A
// cache error deliberately leaves the request alone: context caching is a
// saving, never a reason a generation cannot run.
func (c *geminiContextCache) apply(ctx context.Context, model string, req *generateRequest) {
	head, key, ok := geminiCacheHead(model, req)
	if !ok || c == nil || c.create == nil {
		return
	}

	c.mu.Lock()
	defer c.mu.Unlock()
	if entry, ok := c.entries[key]; ok && c.now().Before(entry.expires) {
		req.CachedContent = entry.name
		clearGeminiCacheHead(req)
		return
	}

	cached, err := c.create(ctx, model, head)
	if err != nil || cached == nil || cached.Name == "" {
		return
	}
	expires := cached.ExpireTime
	if expires.IsZero() {
		expires = c.now().Add(c.ttl)
	}
	c.entries[key] = geminiCacheEntry{name: cached.Name, expires: expires}
	req.CachedContent = cached.Name
	clearGeminiCacheHead(req)
}

// geminiCacheHead returns the stable portion a cached-content resource owns.
// The API needs the system instruction and tool declarations on the resource,
// not beside its name on every later generation.
func geminiCacheHead(model string, req *generateRequest) (*cacheHead, string, bool) {
	head := &cacheHead{
		SystemInstruction: req.SystemInstruction,
		Tools:             req.Tools,
		ToolConfig:        req.ToolConfig,
	}
	raw, err := json.Marshal(head)
	if err != nil || len(raw)/4 < minGeminiCachedTokens {
		return nil, "", false
	}
	digest := sha256.Sum256(append(append([]byte(model), 0), raw...))
	return head, fmt.Sprintf("%x", digest), true
}

func clearGeminiCacheHead(req *generateRequest) {
	req.SystemInstruction = nil
	req.Tools = nil
	req.ToolConfig = nil
}

// geminiThinkingConfig writes the control each generation accepts. Gemini 3
// takes a named level; carrying 2.5's numeric budget into it can end a turn
// without an answer. Off remains absent because models that always think
// reject a zero budget and must keep their own default.
func geminiThinkingConfig(effort llmeffort.Level, model string) *thinkingConfig {
	effort = effort.Fit(capability.For(model))
	if !effort.On() {
		return nil
	}
	if isGemini3(model) {
		level := "HIGH"
		switch effort {
		case llmeffort.Low:
			level = "LOW"
		case llmeffort.Medium:
			level = "MEDIUM"
		}
		return &thinkingConfig{ThinkingLevel: level}
	}
	if budget := effort.ThinkingBudget(0); budget > 0 {
		return &thinkingConfig{ThinkingBudget: &budget}
	}
	return nil
}

func isGemini3(model string) bool {
	model = strings.ToLower(strings.TrimSpace(model))
	if i := strings.LastIndex(model, "/"); i >= 0 {
		model = model[i+1:]
	}
	return strings.HasPrefix(model, "gemini-3")
}

// geminiStop maps this dialect's finish reason onto the caller's closed set. It
// names more blocked endings than anything else the library speaks — safety,
// recitation, protected identifiers, a per-modality copy of each — and they
// are one thing to a caller: the model declined. The rest, including a call
// the API could not parse and a language it would not answer in, are endings
// nothing above acts on differently.
func geminiStop(reason string) llm.StopReason {
	switch reason {
	case "STOP", "FINISH_REASON_UNSPECIFIED", "":
		return llm.StopEnd
	case "MAX_TOKENS":
		return llm.StopLength
	case "SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII",
		"IMAGE_SAFETY", "IMAGE_PROHIBITED_CONTENT", "IMAGE_RECITATION":
		return llm.StopRefusal
	default:
		return llm.StopOther
	}
}

// geminiRefusal is what a declined request says: the sentence the Messages API
// backend uses, so one phrase reads the same from either, and the reason this
// dialect named.
func geminiRefusal(reason string) string {
	msg := "request was declined by the model's safety system"
	if reason != "" {
		msg += " (" + reason + ")"
	}
	return msg
}

// geminiCallSeq numbers the ids we invent for function calls the API sent
// without one. It is process-wide so two rounds of the same session cannot
// hand out the same id, which would let a later tool result pair with an
// earlier call.
var geminiCallSeq atomic.Uint64

func nextGeminiCallID() string {
	return fmt.Sprintf("gemini_call_%d", geminiCallSeq.Add(1))
}

// encodeSignature/decodeSignature carry Gemini's binary thought signature
// through the neutral message types, which are stored as JSON when a session
// is saved. Base64 is the form that survives that round trip.
func encodeSignature(sig []byte) string {
	if len(sig) == 0 {
		return ""
	}
	return base64.StdEncoding.EncodeToString(sig)
}

func decodeSignature(sig string) []byte {
	if sig == "" {
		return nil
	}
	out, err := base64.StdEncoding.DecodeString(sig)
	if err != nil {
		return nil
	}
	return out
}

// signaturePlaceholder is the value Google documents for a function call
// whose real signature is not available: sent in the signature field, it skips
// the validation. The field holds bytes, so these bytes travel base64-encoded
// like every real signature, which is what Google's client libraries send
// when given this text.
//
// Unconfirmed against the live API: Google's documentation does not show the
// wire form. The alternative is the literal string on the wire, which would
// need the part's signature to be a string-backed type.
const signaturePlaceholder = "skip_thought_signature_validator"

// needsCallSignature reports whether a request for the model must carry a
// signature on its function calls. It is false only for a name recognisably
// Gemini 1.x or 2.x, whose models take a call without one. It leans the other
// way for a name it does not recognise, an alias or a model newer than this
// code: one that requires a signature fails the request outright without it,
// and every future model can be expected to require it, while a placeholder
// sent to one that does not is ignored.
func needsCallSignature(model string) bool {
	model = strings.ToLower(strings.TrimSpace(model))
	if i := strings.LastIndex(model, "/"); i >= 0 {
		model = model[i+1:]
	}
	for _, old := range []string{"gemini-1", "gemini-2"} {
		if rest, ok := strings.CutPrefix(model, old); ok {
			// gemini-20 is not 2.0.
			return rest != "" && rest[0] >= '0' && rest[0] <= '9'
		}
	}
	return true
}

// withoutSignatures is the request with no thought part and no real signature,
// whatever the history holds. The exception is the first function call of
// each model turn in the current turn, the one the API validates: it carries
// the placeholder when the model needs one. The current turn starts at the
// last user content; a tool result is a function content, so it does not
// start one.
func withoutSignatures(contents []content, model string) []content {
	kept := make([]content, 0, len(contents))
	// dropped is set while the content before this one was removed for
	// holding nothing but thinking. Its neighbours then meet, and two contents
	// of one role in a row are joined so the request still takes turns.
	dropped := false
	for _, c := range contents {
		var parts []part
		for _, p := range c.Parts {
			if p.Thought {
				continue
			}
			p.ThoughtSignature = nil
			parts = append(parts, p)
		}
		if len(parts) == 0 && len(c.Parts) > 0 {
			dropped = true
			continue
		}
		if last := len(kept) - 1; dropped && last >= 0 && kept[last].Role == c.Role {
			kept[last].Parts = append(kept[last].Parts, parts...)
			dropped = false
			continue
		}
		dropped = false
		c.Parts = parts
		kept = append(kept, c)
	}
	if !needsCallSignature(model) {
		return kept
	}
	start := 0
	for i, c := range kept {
		if c.Role == "user" {
			start = i + 1
		}
	}
	for _, c := range kept[start:] {
		if c.Role != "model" {
			continue
		}
		for i := range c.Parts {
			if c.Parts[i].FunctionCall != nil {
				c.Parts[i].ThoughtSignature = []byte(signaturePlaceholder)
				break
			}
		}
	}
	return kept
}

// appendThought folds one streamed thought part into the reasoning blocks.
// Thinking arrives in chunks and its signature lands on the chunk that closes
// it, so chunks join the open block until one is signed; a signed block is
// finished and the next chunk starts a new one.
func appendThought(blocks []llm.ReasoningBlock, text string, sig []byte) []llm.ReasoningBlock {
	if text == "" && len(sig) == 0 {
		return blocks
	}
	if n := len(blocks); n > 0 && blocks[n-1].Signature == "" {
		blocks[n-1].Text += text
		blocks[n-1].Signature = encodeSignature(sig)
		return blocks
	}
	return append(blocks, llm.ReasoningBlock{Text: text, Signature: encodeSignature(sig)})
}

// toGeminiContents converts the neutral message history to Gemini's shape.
//
// A tool result is addressed by the *name* of the function it answers —
// functionResponse.name has to match the functionCall.name it came from, and
// the ids the rest of the app pairs on are ours, not the API's. So the calls of
// the assistant turn just passed are kept, and each result takes its name
// from the call it answers. Consecutive results merge into one function turn,
// in call order, which is also how Gemini tells apart two calls of the same
// function made in the same round.
func toGeminiContents(messages []llm.Message) ([]content, *content) {
	var contents []content
	var systemInstruction *content

	// lastCalls is the tool calls of the most recent assistant turn and
	// answered how many of them have already been matched; pending collects
	// the results owed to that turn until something else ends the run.
	var lastCalls []llm.ToolCall
	answered := 0
	var pending []part

	flushPending := func() {
		if len(pending) > 0 {
			contents = append(contents, content{Role: "function", Parts: pending})
			pending = nil
		}
	}

	for _, msg := range messages {
		switch msg.Role {
		case llm.RoleSystem:
			systemInstruction = &content{
				Parts: []part{{Text: msg.Content}},
				Role:  "user",
			}
		case llm.RoleUser:
			flushPending()
			// Attachments lead, the sentence follows: inline blobs
			// for the bytes Gemini reads natively, the shared text form for
			// the rest.
			parts := geminiAttachmentParts(msg.Attachments)
			if msg.Content != "" || len(parts) == 0 {
				parts = append(parts, part{Text: msg.Content})
			}
			contents = append(contents, content{Parts: parts, Role: "user"})
		case llm.RoleAssistant:
			flushPending()
			turn := content{Role: "model"}
			// Thinking leads the turn, carrying the signatures back on the
			// parts they arrived on: a Gemini 3 turn whose function calls
			// come back unsigned is one the model cannot pick up where it
			// left off, and it re-plans from the top instead.
			for _, r := range msg.Reasoning {
				if r.Text == "" && r.Signature == "" {
					continue
				}
				turn.Parts = append(turn.Parts, part{
					Text:             r.Text,
					Thought:          true,
					ThoughtSignature: decodeSignature(r.Signature),
				})
			}
			// The text's own signature rides the text part. A turn with no
			// text sends none: a part with only a signature is not one the
			// API is known to take.
			if msg.Content != "" {
				turn.Parts = append(turn.Parts, part{Text: msg.Content, ThoughtSignature: decodeSignature(msg.ContentSignature)})
			}
			for _, tc := range msg.ToolCalls {
				turn.Parts = append(turn.Parts, part{
					FunctionCall: &functionCall{
						Name: tc.Name,
						Args: objectOrEmpty(json.RawMessage(tc.Arguments)),
					},
					ThoughtSignature: decodeSignature(tc.Signature),
				})
			}
			contents = append(contents, turn)
			lastCalls, answered = msg.ToolCalls, 0
		case llm.RoleTool:
			name := msg.ToolCallID
			if i, ok := matchGeminiCall(lastCalls, msg.ToolCallID, answered); ok {
				name = lastCalls[i].Name
				answered = i + 1
			}
			pending = append(pending, part{
				FunctionResponse: &functionResponse{
					Name:     name,
					Response: map[string]any{"result": msg.Content},
					// A function response may carry media of its own, which
					// is how a reader that landed on an image shows it rather
					// than describing it. Anything else the result carried is
					// left off: the text already says what the file was.
					Parts: geminiResponseParts(msg.Attachments),
				},
			})
		}
	}
	flushPending()

	return contents, systemInstruction
}

// matchGeminiCall finds the call a tool result answers: the one carrying its
// id, or failing that the next call not yet answered — results are appended
// in call order, so position is a sound fallback for the histories (a resumed
// session, a hand-built message list) whose ids do not line up.
func matchGeminiCall(calls []llm.ToolCall, id string, answered int) (int, bool) {
	if id != "" {
		for i, tc := range calls {
			if tc.ID == id {
				return i, true
			}
		}
	}
	if answered < len(calls) {
		return answered, true
	}
	return 0, false
}

// geminiResponseParts carries the images on a tool result as inline media on
// the function response.
func geminiResponseParts(atts []attachment.Attachment) []functionResponsePart {
	var parts []functionResponsePart
	for _, a := range atts {
		if a.Kind != attachment.Image {
			continue
		}
		parts = append(parts, functionResponsePart{
			InlineData: &blob{Data: a.Data, MIMEType: a.MediaType},
		})
	}
	return parts
}

// geminiAttachmentParts carries a user message's attachments as inline data.
// Gemini takes images, PDFs and recordings as blobs, all three in the same
// part; text attachments stay text, and so does a recording in a format the
// model's list does not name. Each is led by its label as a text part.
func geminiAttachmentParts(atts []attachment.Attachment) []part {
	var parts []part
	for _, a := range atts {
		parts = append(parts, part{Text: a.Label()})
		switch a.Kind {
		case attachment.Image, attachment.Document:
			parts = append(parts, part{
				InlineData: &blob{Data: a.Data, MIMEType: a.MediaType},
			})
		case attachment.Audio:
			if mimeType, ok := geminiAudioMIME(a.MediaType); ok {
				parts = append(parts, part{
					InlineData: &blob{Data: a.Data, MIMEType: mimeType},
				})
			} else {
				parts = append(parts, part{Text: a.AsText()})
			}
		default:
			parts = append(parts, part{Text: a.AsText()})
		}
	}
	return parts
}

// geminiAudioMIME is the name Gemini's list of accepted audio formats gives
// one, and whether the format is on that list at all — WAV, MP3, AIFF and Ogg
// are. A format that is not goes as the fallback note: an inline blob under a
// media type the model does not take fails the whole request, and losing the
// turn is a worse answer than losing one part of the message.
//
// The list is not the IANA register. MP3 is `audio/mp3` there, where the
// register, the chip, the fallback note and both OpenAI dialects call it
// `audio/mpeg`. Translating in the converter rather than at the sniffer keeps
// the name a reader is shown the name the format actually has, and keeps one
// vendor's spelling out of the type every other vendor is handed.
func geminiAudioMIME(mediaType string) (string, bool) {
	switch mediaType {
	case "audio/mpeg":
		return "audio/mp3", true
	case "audio/wav", "audio/aiff", "audio/ogg":
		return mediaType, true
	}
	return "", false
}

func toGeminiTools(tools []llm.Tool) []tool {
	decls := make([]functionDeclaration, len(tools))
	for i, t := range tools {
		decls[i] = functionDeclaration{
			Name:                 t.Name,
			Description:          t.Description,
			ParametersJSONSchema: validSchema(t.Parameters),
		}
	}
	return []tool{{FunctionDeclarations: decls}}
}

// applyGeminiRequestShape puts either the answer's schema or the tools on
// the config — never both. This is the dialect that decides that for all of
// them: it refuses a request carrying function declarations and a response
// schema together, so the pair cannot be something a caller is allowed to
// send anywhere.
//
// The schema goes in the JSON Schema field rather than the older one beside
// it: that one is an OpenAPI subset and drops the keys a strict schema is
// made of. The mime type is not optional decoration — the schema is ignored
// without it — and the schema's name has nowhere to go here, which is why
// the neutral form carries a name this dialect never sends.
func applyGeminiRequestShape(req *generateRequest, opts llm.CompletionOpts, model string) {
	if schema := opts.SchemaFor(model); schema != nil {
		req.GenerationConfig.ResponseMIMEType = "application/json"
		req.GenerationConfig.ResponseJSONSchema = validSchema(schema.Schema)
		return
	}
	if len(opts.Tools) == 0 {
		return
	}
	req.Tools = toGeminiTools(opts.Tools)
	if opts.ToolChoice != "" {
		req.ToolConfig = toGeminiToolConfig(opts.ToolChoice)
	}
}

func toGeminiToolConfig(choice string) *toolConfig {
	var mode string
	switch choice {
	case "auto":
		mode = "AUTO"
	case "any", "required":
		mode = "ANY"
	case "none":
		mode = "NONE"
	default:
		mode = "AUTO"
	}
	return &toolConfig{
		FunctionCallingConfig: &functionCallingConfig{Mode: mode},
	}
}

// validSchema is a caller's JSON Schema as it goes on the wire, which is as it
// was written. Nothing is sent for one that is empty or that is not JSON: an
// invalid fragment would fail the marshalling of the whole request.
func validSchema(raw json.RawMessage) json.RawMessage {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || string(trimmed) == "null" || !json.Valid(trimmed) {
		return nil
	}
	return trimmed
}

func init() {
	llm.RegisterBuiltin("gemini", func(opts llm.ResolveOpts) (llm.Provider, error) {
		return New(opts)
	})
	llm.RegisterDefaults("gemini", llm.ProviderDefaults{
		Model:      defaultGeminiModel,
		CheapModel: cheapGeminiModel,
	})
	catalog.Register("gemini", []string{
		"gemini-3.7-flash",
		"gemini-3.1-pro-preview",
		"gemini-2.5-pro",
		"gemini-2.5-flash",
	})
}
