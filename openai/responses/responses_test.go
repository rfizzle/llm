package responses

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/cache"
	"github.com/rfizzle/llm/catalog"
	"github.com/rfizzle/llm/effort"
	"github.com/rfizzle/llm/failure"
	"github.com/rfizzle/llm/internal/llmtest"
	"github.com/rfizzle/llm/internal/testhttp"
)

// responsesServer stands in for the /v1/responses endpoint, capturing the
// request and replaying a scripted event stream.
func responsesServer(t *testing.T, events []string, capture *responsesRequest) *testhttp.Server {
	t.Helper()
	srv := llmtest.HTTP.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/responses" {
			t.Errorf("expected the responses endpoint, got %q", r.URL.Path)
		}
		if capture != nil {
			raw, _ := io.ReadAll(r.Body)
			if err := json.Unmarshal(raw, capture); err != nil {
				t.Errorf("decode request: %v", err)
			}
		}
		w.Header().Set("Content-Type", "text/event-stream")
		flusher := w.(http.Flusher)
		for _, ev := range events {
			fmt.Fprintf(w, "%s\n\n", ev)
			flusher.Flush()
		}
	}))
	t.Cleanup(srv.Close)
	return srv
}

func newTestResponses(baseURL, model string) *Provider {
	return NewWith(Config{HTTPClient: llmtest.HTTP.Client(), APIKey: "test-key", BaseURL: baseURL + "/v1", Model: model})
}

func TestOpenAIResponses_Name(t *testing.T) {
	if got := newTestResponses("http://unused", "").Name(); got != "openai-responses" {
		t.Errorf("expected 'openai-responses', got %q", got)
	}
	if got := NewWith(Config{APIKey: "k", BaseURL: "http://unused", Model: "m", Name: "gateway"}).Name(); got != "gateway" {
		t.Errorf("a profile should be able to name it, got %q", got)
	}
}

func TestOpenAIResponses_StreamsText(t *testing.T) {
	srv := responsesServer(t, []string{
		`data: {"type":"response.created"}`,
		`data: {"type":"response.output_text.delta","delta":"Hello"}`,
		`data: {"type":"response.output_text.delta","delta":", world"}`,
		`data: {"type":"response.completed","response":{"status":"completed","output":[],` +
			`"usage":{"input_tokens":11,"output_tokens":3,"input_tokens_details":{"cached_tokens":7}}}}`,
	}, nil)

	p := newTestResponses(srv.URL, "gpt-5.6-terra")
	ch, err := p.StreamCompletion(context.Background(), []llm.Message{{Role: llm.RoleUser, Content: "hi"}}, llm.CompletionOpts{})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	text, calls, usage, err := llmtest.Drain(t, ch)
	if err != nil {
		t.Fatalf("unexpected stream error: %v", err)
	}
	if text != "Hello, world" {
		t.Fatalf("unexpected text: %q", text)
	}
	if len(calls) != 0 {
		t.Fatalf("expected no tool calls, got %v", calls)
	}
	if usage == nil || usage.PromptTokens != 11 || usage.CompletionTokens != 3 || usage.CachedTokens != 7 || usage.Reports != cache.FieldCachedTokens {
		t.Fatalf("unexpected usage: %+v", usage)
	}
}

func TestOpenAIResponses_ReadsToolCallsFromTheFinishedResponse(t *testing.T) {
	srv := responsesServer(t, []string{
		`data: {"type":"response.output_item.added","item":{"type":"function_call","call_id":"call_1","name":"bash"}}`,
		`data: {"type":"response.function_call_arguments.delta","delta":"{\"cmd\""}`,
		`data: {"type":"response.completed","response":{"status":"completed","output":[` +
			`{"type":"reasoning","summary":[]},` +
			`{"type":"function_call","call_id":"call_1","name":"bash","arguments":"{\"cmd\":\"ls\"}"},` +
			`{"type":"function_call","call_id":"call_2","name":"read","arguments":"{\"path\":\"go.mod\"}"}],` +
			`"usage":{"input_tokens":40,"output_tokens":9}}}`,
	}, nil)

	p := newTestResponses(srv.URL, "gpt-5.6-terra")
	ch, _ := p.StreamCompletion(context.Background(), []llm.Message{{Role: llm.RoleUser, Content: "list"}}, llm.CompletionOpts{})
	_, calls, usage, err := llmtest.Drain(t, ch)
	if err != nil {
		t.Fatalf("unexpected stream error: %v", err)
	}
	if len(calls) != 2 {
		t.Fatalf("expected both calls in order, got %v", calls)
	}
	if calls[0].ID != "call_1" || calls[0].Name != "bash" || calls[0].Arguments != `{"cmd":"ls"}` {
		t.Fatalf("unexpected first call: %+v", calls[0])
	}
	if calls[1].ID != "call_2" {
		t.Fatalf("unexpected second call: %+v", calls[1])
	}
	if usage == nil || usage.PromptTokens != 40 {
		t.Fatalf("unexpected usage: %+v", usage)
	}
}

// A gateway that relays item events but drops the finished output list should
// still produce usable tool calls.
func TestOpenAIResponses_FallsBackToItemEvents(t *testing.T) {
	srv := responsesServer(t, []string{
		`data: {"type":"response.output_item.done","item":{"type":"function_call","call_id":"call_1","name":"bash","arguments":"{\"cmd\":\"ls\"}"}}`,
		`data: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":5,"output_tokens":1}}}`,
	}, nil)

	p := newTestResponses(srv.URL, "gpt-5.6-luna")
	ch, _ := p.StreamCompletion(context.Background(), []llm.Message{{Role: llm.RoleUser, Content: "list"}}, llm.CompletionOpts{})
	_, calls, _, err := llmtest.Drain(t, ch)
	if err != nil {
		t.Fatalf("unexpected stream error: %v", err)
	}
	if len(calls) != 1 || calls[0].ID != "call_1" || calls[0].Arguments != `{"cmd":"ls"}` {
		t.Fatalf("unexpected calls: %v", calls)
	}
}

func TestOpenAIResponses_EndsCleanlyWithoutATerminalEvent(t *testing.T) {
	srv := responsesServer(t, []string{
		`data: {"type":"response.output_text.delta","delta":"partial"}`,
	}, nil)

	p := newTestResponses(srv.URL, "gpt-4.1")
	ch, _ := p.StreamCompletion(context.Background(), []llm.Message{{Role: llm.RoleUser, Content: "hi"}}, llm.CompletionOpts{})
	text, _, _, err := llmtest.Drain(t, ch)
	if err != nil {
		t.Fatalf("a truncated stream should not error: %v", err)
	}
	if text != "partial" {
		t.Fatalf("the delivered text should survive, got %q", text)
	}
}

func TestOpenAIResponses_SurfacesAFailureEvent(t *testing.T) {
	srv := responsesServer(t, []string{
		`data: {"type":"response.failed","response":{"status":"failed","error":{"message":"context length exceeded","code":"context_length_exceeded"}}}`,
	}, nil)

	p := newTestResponses(srv.URL, "gpt-4.1")
	ch, _ := p.StreamCompletion(context.Background(), []llm.Message{{Role: llm.RoleUser, Content: "hi"}}, llm.CompletionOpts{})
	_, _, _, err := llmtest.Drain(t, ch)
	if err == nil || !strings.Contains(err.Error(), "context length exceeded") {
		t.Fatalf("the API's message should reach the user, got %v", err)
	}
}

func TestOpenAIResponses_ClassifiesHTTPErrors(t *testing.T) {
	srv := llmtest.HTTP.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusUnauthorized)
		_, _ = w.Write([]byte(`{"error":{"message":"Incorrect API key provided","type":"invalid_request_error"}}`))
	}))
	defer srv.Close()

	p := newTestResponses(srv.URL, "gpt-4.1")
	_, err := p.StreamCompletion(context.Background(), []llm.Message{{Role: llm.RoleUser, Content: "hi"}}, llm.CompletionOpts{})
	if err == nil {
		t.Fatal("expected an error")
	}
	if !errors.Is(err, failure.ErrAuth) {
		t.Fatalf("a 401 should read as an auth failure, got %v", err)
	}
	if !strings.Contains(err.Error(), "Incorrect API key provided") {
		t.Fatalf("the API's own message should survive, got %v", err)
	}
}

func TestOpenAIResponses_BuildsTheInputList(t *testing.T) {
	var got responsesRequest
	srv := responsesServer(t, []string{
		`data: {"type":"response.completed","response":{"status":"completed","output":[]}}`,
	}, &got)

	p := newTestResponses(srv.URL, "gpt-5.6-terra")
	temp := 0.3
	ch, err := p.StreamCompletion(context.Background(), []llm.Message{
		{Role: llm.RoleSystem, Content: "be terse"},
		{Role: llm.RoleUser, Content: "list files"},
		{Role: llm.RoleAssistant, Content: "on it", ToolCalls: []llm.ToolCall{{ID: "call_1", Name: "bash", Arguments: `{"cmd":"ls"}`}}},
		{Role: llm.RoleTool, ToolCallID: "call_1", Content: "go.mod"},
	}, llm.CompletionOpts{
		Tools:       []llm.Tool{{Name: "bash", Description: "run a command", Parameters: json.RawMessage(`{"type":"object"}`)}},
		ToolChoice:  "auto",
		Temperature: &temp,
		MaxTokens:   2048,
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	for range ch {
	}

	if got.Instructions != "be terse" {
		t.Fatalf("the system prompt belongs in instructions, got %q", got.Instructions)
	}
	if got.Store {
		t.Fatal("the app sends the whole conversation; the endpoint should not store it")
	}
	if got.PromptCacheKey == "" || got.PromptCacheOptions == nil || got.PromptCacheOptions.TTL != "30m" {
		t.Fatalf("a GPT-5.6 request should opt into the durable cache route, got %+v / %+v", got.PromptCacheKey, got.PromptCacheOptions)
	}
	if !got.Stream || got.MaxOutput != 2048 || got.Temperature == nil || *got.Temperature != 0.3 {
		t.Fatalf("unexpected request options: %+v", got)
	}
	if len(got.Input) != 4 {
		t.Fatalf("expected four input items, got %d: %+v", len(got.Input), got.Input)
	}
	if got.Input[0].Type != "message" || got.Input[0].Role != "user" || got.Input[0].Content[0].Type != "input_text" {
		t.Fatalf("unexpected user item: %+v", got.Input[0])
	}
	if got.Input[1].Content[0].Type != "output_text" {
		t.Fatalf("assistant text uses output_text, got %+v", got.Input[1])
	}
	if got.Input[2].Type != "function_call" || got.Input[2].CallID != "call_1" || got.Input[2].Arguments != `{"cmd":"ls"}` {
		t.Fatalf("the call should be its own item: %+v", got.Input[2])
	}
	if got.Input[3].Type != "function_call_output" || got.Input[3].CallID != "call_1" || got.Input[3].Output != "go.mod" {
		t.Fatalf("the result should be its own item: %+v", got.Input[3])
	}
	if len(got.Tools) != 1 || got.Tools[0].Type != "function" || got.Tools[0].Name != "bash" {
		t.Fatalf("tools are flattened in this dialect: %+v", got.Tools)
	}
	if got.Tools[0].Strict == nil || *got.Tools[0].Strict {
		t.Fatal("strict mode would reject the app's permissive schemas")
	}
}

func TestOpenAIResponses_CacheKeyFollowsTheFixedOpening(t *testing.T) {
	key := func(messages []llm.Message, tools []llm.Tool) string {
		var got responsesRequest
		srv := responsesServer(t, []string{
			`data: {"type":"response.completed","response":{"status":"completed","output":[]}}`,
		}, &got)
		ch, err := newTestResponses(srv.URL, "gpt-5.6-terra").StreamCompletion(context.Background(), messages,
			llm.CompletionOpts{Tools: tools})
		if err != nil {
			t.Fatal(err)
		}
		if _, _, _, err := llmtest.Drain(t, ch); err != nil {
			t.Fatal(err)
		}
		return got.PromptCacheKey
	}

	tools := []llm.Tool{{Name: "read_file", Description: "Read a file", Parameters: json.RawMessage(`{"type":"object"}`)}}
	first := key([]llm.Message{{Role: llm.RoleSystem, Content: "be terse"}, {Role: llm.RoleUser, Content: "read a.go"}}, tools)
	second := key([]llm.Message{{Role: llm.RoleSystem, Content: "be terse"}, {Role: llm.RoleUser, Content: "read b.go"}}, tools)
	changedPrompt := key([]llm.Message{{Role: llm.RoleSystem, Content: "be precise"}, {Role: llm.RoleUser, Content: "read b.go"}}, tools)
	changedTools := key([]llm.Message{{Role: llm.RoleSystem, Content: "be terse"}, {Role: llm.RoleUser, Content: "read b.go"}}, nil)

	if first == "" || first != second {
		t.Fatalf("the dynamic user turn must not split a cache route: %q / %q", first, second)
	}
	if first == changedPrompt || first == changedTools {
		t.Fatalf("a changed fixed opening must use a different cache route: %q / %q / %q", first, changedPrompt, changedTools)
	}
}

func TestOpenAIResponses_BoundedGPT56CallUsesLowVerbosity(t *testing.T) {
	var got responsesRequest
	srv := responsesServer(t, []string{
		`data: {"type":"response.completed","response":{"status":"completed","output":[]}}`,
	}, &got)
	ch, err := newTestResponses(srv.URL, "gpt-5.6-luna").StreamCompletion(context.Background(),
		[]llm.Message{{Role: llm.RoleUser, Content: "name this session"}}, llm.CompletionOpts{MaxTokens: 512})
	if err != nil {
		t.Fatal(err)
	}
	if _, _, _, err := llmtest.Drain(t, ch); err != nil {
		t.Fatal(err)
	}
	if got.Text == nil || got.Text.Verbosity != "low" {
		t.Fatalf("a bounded auxiliary call should ask for terse output, got %+v", got.Text)
	}
}

func TestOpenAIResponses_OmitsUnsetOptions(t *testing.T) {
	var got map[string]any
	srv := llmtest.HTTP.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewDecoder(r.Body).Decode(&got)
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}\n\n")
	}))
	defer srv.Close()

	p := newTestResponses(srv.URL, "gpt-5.6-terra")
	ch, _ := p.StreamCompletion(context.Background(), []llm.Message{{Role: llm.RoleUser, Content: "hi"}}, llm.CompletionOpts{})
	for range ch {
	}

	// A reasoning model rejects a temperature it never asked for; anything
	// the session did not set must not appear on the wire.
	for _, key := range []string{"temperature", "max_output_tokens", "tools", "tool_choice", "instructions"} {
		if _, present := got[key]; present {
			t.Fatalf("%q should be omitted when unset, got %v", key, got[key])
		}
	}
}

func TestOpenAIResponses_ListModels(t *testing.T) {
	srv := llmtest.HTTP.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !strings.HasSuffix(r.URL.Path, "/models") {
			t.Errorf("expected the models endpoint, got %q", r.URL.Path)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"data":[{"id":"gpt-5.6-terra"},{"id":"text-embedding-3-small"}]}`))
	}))
	defer srv.Close()

	names, err := newTestResponses(srv.URL, "gpt-5.6-terra").ListModels(context.Background())
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(names) != 1 || names[0] != "gpt-5.6-terra" {
		t.Fatalf("unexpected catalog: %v", names)
	}
}

func TestNewOpenAIResponses_RequiresAKey(t *testing.T) {
	t.Setenv("ACME_API_KEY", "")
	t.Setenv("OPENAI_API_KEY", "")
	t.Setenv("ACME_BASE_URL", "")
	if _, err := New(llm.ResolveOpts{}); err == nil {
		t.Fatal("expected a missing-key error")
	}
	p, err := New(llm.ResolveOpts{APIKey: "k"})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if p.model != defaultResponsesModel || p.baseURL != defaultResponsesBaseURL {
		t.Fatalf("unexpected defaults: %+v", p)
	}
}

func TestOpenAIResponses_IsRegistered(t *testing.T) {
	p, err := llm.Resolve("openai-responses", llm.ResolveOpts{APIKey: "k", Model: "gpt-5.6-terra"})
	if err != nil {
		t.Fatalf("the dialect should be resolvable: %v", err)
	}
	if p.Name() != "openai-responses" {
		t.Fatalf("unexpected name: %q", p.Name())
	}
	if _, ok := p.(catalog.Lister); !ok {
		t.Fatal("the dialect should support model discovery")
	}
	if d := llm.Defaults("openai-responses"); d.BaseURL != defaultResponsesBaseURL {
		t.Fatalf("unexpected defaults: %+v", d)
	}
}

func TestOpenAIResponses_SendsReasoningOnlyWhenAsked(t *testing.T) {
	events := []string{`data: {"type":"response.completed","response":{"status":"completed","output":[]}}`}

	var off responsesRequest
	p := newTestResponses(responsesServer(t, events, &off).URL, "gpt-4.1")
	ch, err := p.StreamCompletion(context.Background(), []llm.Message{{Role: llm.RoleUser, Content: "hi"}}, llm.CompletionOpts{})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if _, _, _, err := llmtest.Drain(t, ch); err != nil {
		t.Fatalf("unexpected stream error: %v", err)
	}
	// The field must be absent, not "off": the Responses API serves models
	// that have no reasoning to spend and they reject the object outright.
	if off.Reasoning != nil {
		t.Fatalf("effort off must send no reasoning object, got %+v", off.Reasoning)
	}

	var high responsesRequest
	p = newTestResponses(responsesServer(t, events, &high).URL, "gpt-5.6-terra")
	ch, err = p.StreamCompletion(context.Background(), []llm.Message{{Role: llm.RoleUser, Content: "hi"}},
		llm.CompletionOpts{Effort: effort.High})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if _, _, _, err := llmtest.Drain(t, ch); err != nil {
		t.Fatalf("unexpected stream error: %v", err)
	}
	if high.Reasoning == nil || high.Reasoning.Effort != "high" {
		t.Fatalf("expected reasoning effort high, got %+v", high.Reasoning)
	}
}

func TestOpenAIResponses_SendsGPT56MaxReasoning(t *testing.T) {
	events := []string{`data: {"type":"response.completed","response":{"status":"completed","output":[]}}`}
	var got responsesRequest
	p := newTestResponses(responsesServer(t, events, &got).URL, "gpt-5.6-terra")
	ch, err := p.StreamCompletion(context.Background(), []llm.Message{{Role: llm.RoleUser, Content: "solve this"}},
		llm.CompletionOpts{Effort: effort.Max})
	if err != nil {
		t.Fatal(err)
	}
	if _, _, _, err := llmtest.Drain(t, ch); err != nil {
		t.Fatal(err)
	}
	if got.Reasoning == nil || got.Reasoning.Effort != "max" {
		t.Fatalf("GPT-5.6 Terra must receive its max effort rung, got %+v", got.Reasoning)
	}
}

// This API puts the schema under the answer's text settings, and the tool
// choice goes with the tools it is a sentence about.
func TestOpenAIResponses_SchemaGoesUnderTheTextFormat(t *testing.T) {
	events := []string{`data: {"type":"response.completed","response":{"status":"completed","output":[]}}`}
	opts := llm.CompletionOpts{
		Tools:          []llm.Tool{{Name: "decide", Parameters: json.RawMessage(`{"type":"object"}`)}},
		ToolChoice:     llm.ToolChoiceAuto,
		ResponseSchema: &llm.ResponseSchema{Name: "verdict", Schema: json.RawMessage(`{"type":"object","additionalProperties":false}`)},
	}

	var withSchema responsesRequest
	p := newTestResponses(responsesServer(t, events, &withSchema).URL, "gpt-5.6-terra")
	ch, err := p.StreamCompletion(context.Background(), []llm.Message{{Role: llm.RoleUser, Content: "hi"}}, opts)
	if err != nil {
		t.Fatal(err)
	}
	if _, _, _, err := llmtest.Drain(t, ch); err != nil {
		t.Fatal(err)
	}
	if withSchema.Text == nil {
		t.Fatal("expected a text format on the request")
	}
	f := withSchema.Text.Format
	if f.Type != "json_schema" || f.Name != "verdict" || !f.Strict || len(f.Schema) == 0 {
		t.Errorf("format = %+v", f)
	}
	if len(withSchema.Tools) != 0 || withSchema.ToolChoice != "" {
		t.Errorf("a schema request carries no tools and no choice, got %+v / %q", withSchema.Tools, withSchema.ToolChoice)
	}

	var withTools responsesRequest
	p = newTestResponses(responsesServer(t, events, &withTools).URL, "gpt-3.5-turbo")
	ch, err = p.StreamCompletion(context.Background(), []llm.Message{{Role: llm.RoleUser, Content: "hi"}}, opts)
	if err != nil {
		t.Fatal(err)
	}
	if _, _, _, err := llmtest.Drain(t, ch); err != nil {
		t.Fatal(err)
	}
	if withTools.Text != nil {
		t.Errorf("a model without structured output must be sent no format, got %+v", withTools.Text)
	}
	if len(withTools.Tools) != 1 || withTools.ToolChoice != llm.ToolChoiceAuto {
		t.Errorf("the tool path must be untouched, got %+v / %q", withTools.Tools, withTools.ToolChoice)
	}
}

// This dialect stores nothing at the client's request, so a round's thinking only
// survives if it is asked for sealed and handed straight back.
func TestOpenAIResponses_CapturesTheSealedReasoning(t *testing.T) {
	var got responsesRequest
	srv := responsesServer(t, []string{
		`data: {"type":"response.output_item.done","item":{"type":"reasoning","id":"rs_1","encrypted_content":"sealed-1"}}`,
		`data: {"type":"response.output_item.done","item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"bash","arguments":"{}"}}`,
		`data: {"type":"response.completed","response":{"status":"completed","output":[` +
			`{"type":"reasoning","id":"rs_1","encrypted_content":"sealed-1"},` +
			`{"type":"reasoning","id":"rs_2"},` +
			`{"type":"function_call","call_id":"call_1","name":"bash","arguments":"{}"}]}}`,
	}, &got)

	p := newTestResponses(srv.URL, "gpt-5.6-terra")
	ch, err := p.StreamCompletion(context.Background(), []llm.Message{{Role: llm.RoleUser, Content: "hi"}},
		llm.CompletionOpts{Effort: effort.High})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	var blocks []llm.ReasoningBlock
	for ev := range ch {
		if ev.Err != nil {
			t.Fatalf("unexpected stream error: %v", ev.Err)
		}
		if len(ev.Reasoning) > 0 {
			blocks = ev.Reasoning
		}
	}

	// Sealing has to be asked for by name; without it the item comes back as
	// an id addressing a response nothing kept.
	if len(got.Include) != 1 || got.Include[0] != includeEncryptedReasoning {
		t.Fatalf("expected the sealed reasoning to be asked for, got %v", got.Include)
	}
	// rs_2 arrived unsealed and is not replayable, so it is not carried.
	if len(blocks) != 1 {
		t.Fatalf("expected one replayable block, got %+v", blocks)
	}
	if blocks[0].Signature != "rs_1" || blocks[0].Redacted != "sealed-1" || blocks[0].Text != "" {
		t.Fatalf("unexpected block: %+v", blocks[0])
	}
}

// A stream that broke hands back what it did deliver so the round can be
// continued, and what it delivered includes the thinking behind the calls.
func TestOpenAIResponses_KeepsReasoningThroughADrop(t *testing.T) {
	// The item is named twice on purpose: one item is one block however many
	// events mention it.
	items := []string{
		`data: {"type":"response.output_item.done","item":{"type":"reasoning","id":"rs_1","encrypted_content":"sealed-1"}}`,
		`data: {"type":"response.output_item.done","item":{"type":"reasoning","id":"rs_1","encrypted_content":"sealed-1"}}`,
	}
	for name, events := range map[string][]string{
		"no terminal event": items,
		"a failure":         append(append([]string{}, items...), `data: {"type":"response.failed","response":{"status":"failed","error":{"message":"upstream closed"}}}`),
	} {
		t.Run(name, func(t *testing.T) {
			p := newTestResponses(responsesServer(t, events, nil).URL, "gpt-5.6-terra")
			ch, err := p.StreamCompletion(context.Background(), []llm.Message{{Role: llm.RoleUser, Content: "hi"}},
				llm.CompletionOpts{Effort: effort.High})
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			var blocks []llm.ReasoningBlock
			for ev := range ch {
				if len(ev.Reasoning) > 0 {
					blocks = ev.Reasoning
				}
			}
			if len(blocks) != 1 || blocks[0].Signature != "rs_1" || blocks[0].Redacted != "sealed-1" {
				t.Fatalf("expected the one block the stream delivered, got %+v", blocks)
			}
		})
	}
}

func TestOpenAIResponses_ReplaysReasoningAheadOfItsCalls(t *testing.T) {
	var got responsesRequest
	srv := responsesServer(t, []string{
		`data: {"type":"response.completed","response":{"status":"completed","output":[]}}`,
	}, &got)

	p := newTestResponses(srv.URL, "gpt-5.6-terra")
	ch, err := p.StreamCompletion(context.Background(), []llm.Message{
		{Role: llm.RoleUser, Content: "list files"},
		{
			Role:    llm.RoleAssistant,
			Content: "on it",
			Reasoning: []llm.ReasoningBlock{
				{Signature: "rs_1", Redacted: "sealed-1"},
				// The signed-text form another dialect produces: nothing
				// here can take it back, so it must not go out.
				{Signature: "sig", Text: "thinking out loud"},
			},
			ToolCalls: []llm.ToolCall{{ID: "call_1", Name: "bash", Arguments: `{"cmd":"ls"}`}},
		},
		{Role: llm.RoleTool, ToolCallID: "call_1", Content: "go.mod"},
	}, llm.CompletionOpts{Effort: effort.High})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if _, _, _, err := llmtest.Drain(t, ch); err != nil {
		t.Fatalf("unexpected stream error: %v", err)
	}

	var types []string
	for _, item := range got.Input {
		types = append(types, item.Type)
	}
	want := []string{"message", "reasoning", "message", "function_call", "function_call_output"}
	if strings.Join(types, ",") != strings.Join(want, ",") {
		t.Fatalf("thinking leads the turn it explains: got %v, want %v", types, want)
	}
	item := got.Input[1]
	if item.ID != "rs_1" || item.EncryptedContent != "sealed-1" {
		t.Fatalf("the item goes back as it arrived, got %+v", item)
	}
	// The readable half is empty and still required.
	if string(item.Summary) != "[]" {
		t.Fatalf("expected an empty summary, got %q", string(item.Summary))
	}
}

// A session that switched to a model with no reasoning still carries the
// thinking of the rounds before the switch. It must not go out: the model
// that would receive it never issued it and does not take the item.
func TestOpenAIResponses_SendsNoReasoningToAModelWithout(t *testing.T) {
	var got responsesRequest
	srv := responsesServer(t, []string{
		`data: {"type":"response.completed","response":{"status":"completed","output":[]}}`,
	}, &got)

	p := newTestResponses(srv.URL, "gpt-4.1")
	ch, err := p.StreamCompletion(context.Background(), []llm.Message{
		{Role: llm.RoleUser, Content: "list files"},
		{
			Role:      llm.RoleAssistant,
			Reasoning: []llm.ReasoningBlock{{Signature: "rs_1", Redacted: "sealed-1"}},
			ToolCalls: []llm.ToolCall{{ID: "call_1", Name: "bash", Arguments: `{"cmd":"ls"}`}},
		},
		{Role: llm.RoleTool, ToolCallID: "call_1", Content: "go.mod"},
	}, llm.CompletionOpts{Effort: effort.High})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if _, _, _, err := llmtest.Drain(t, ch); err != nil {
		t.Fatalf("unexpected stream error: %v", err)
	}

	if got.Reasoning != nil || got.Include != nil {
		t.Fatalf("this model is asked to think about nothing: %+v / %v", got.Reasoning, got.Include)
	}
	for _, item := range got.Input {
		if item.Type == "reasoning" {
			t.Fatalf("a reasoning item reached a model without reasoning: %+v", item)
		}
	}
}

// A model with nothing to replay — a non-reasoning one, or a conversation
// resumed from a store written before any of this — is sent the request it
// was sent before.
func TestOpenAIResponses_SendsNothingExtraWithoutReasoning(t *testing.T) {
	var got map[string]any
	srv := llmtest.HTTP.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewDecoder(r.Body).Decode(&got)
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}\n\n")
	}))
	defer srv.Close()

	p := newTestResponses(srv.URL, "gpt-4.1")
	ch, err := p.StreamCompletion(context.Background(), []llm.Message{
		{Role: llm.RoleUser, Content: "list files"},
		{Role: llm.RoleAssistant, ToolCalls: []llm.ToolCall{{ID: "call_1", Name: "bash", Arguments: `{"cmd":"ls"}`}}},
		{Role: llm.RoleTool, ToolCallID: "call_1", Content: "go.mod"},
	}, llm.CompletionOpts{})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if _, _, _, err := llmtest.Drain(t, ch); err != nil {
		t.Fatalf("unexpected stream error: %v", err)
	}

	if _, present := got["include"]; present {
		t.Fatalf("a model that seals no thinking must not be asked for any, got %v", got["include"])
	}
	input, _ := got["input"].([]any)
	if len(input) != 3 {
		t.Fatalf("expected the three items of the old shape, got %v", input)
	}
	for _, raw := range input {
		item, _ := raw.(map[string]any)
		if item["type"] == "reasoning" {
			t.Fatalf("nothing to replay, yet a reasoning item went out: %v", item)
		}
		for _, key := range []string{"id", "summary", "encrypted_content"} {
			if _, present := item[key]; present {
				t.Fatalf("%q should be omitted on a %v item, got %v", key, item["type"], item[key])
			}
		}
	}
}

func TestResponsesStop_MapsEveryEndingTheDialectNames(t *testing.T) {
	incomplete := func(reason string) responseEvent {
		var ev responseEvent
		ev.Type = eventIncomplete
		ev.Response.Status = "incomplete"
		if reason != "" {
			ev.Response.IncompleteDetails = &responseIncomplete{Reason: reason}
		}
		return ev
	}
	completed := func() responseEvent {
		var ev responseEvent
		ev.Type = eventCompleted
		ev.Response.Status = "completed"
		return ev
	}
	cases := []struct {
		name string
		ev   responseEvent
		want llm.StopReason
	}{
		{"completed", completed(), llm.StopEnd},
		{"out of output budget", incomplete("max_output_tokens"), llm.StopLength},
		{"filtered", incomplete("content_filter"), llm.StopRefusal},
		// Unfinished, and the API would not say why: not an answer, and not
		// a truncation anything can continue from either.
		{"unexplained", incomplete(""), llm.StopOther},
		{"a reason this API has not invented yet", incomplete("something_new"), llm.StopOther},
	}
	for _, tc := range cases {
		if got := responsesStop(tc.ev); got != tc.want {
			t.Errorf("%s: responsesStop = %q, want %q", tc.name, got, tc.want)
		}
	}
}

func TestResponses_CeilingKeepsTheTextAndDropsTheUnfinishedCall(t *testing.T) {
	events := []string{
		`data: {"type":"response.output_text.delta","delta":"I will read both"}`,
		`data: {"type":"response.output_item.done","item":{"type":"function_call","id":"item_1","call_id":"call_1","name":"read_file","arguments":"{\"path\":\"a.go\"}"}}`,
		`data: {"type":"response.output_item.done","item":{"type":"function_call","id":"item_2","call_id":"call_2","name":"write_file","arguments":"{\"path\":\"b.go\",\"content\":\"pack"}}`,
		`data: {"type":"response.incomplete","response":{"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"output":[],"usage":{"input_tokens":10,"output_tokens":4096}}}`,
	}
	p := newTestResponses(responsesServer(t, events, nil).URL, "gpt-5")
	ch, err := p.StreamCompletion(context.Background(), []llm.Message{{Role: llm.RoleUser, Content: "read both"}}, llm.CompletionOpts{})
	if err != nil {
		t.Fatal(err)
	}
	var text string
	var final llm.StreamEvent
	for ev := range ch {
		if ev.Err != nil {
			t.Fatalf("stream error: %v", ev.Err)
		}
		text += ev.Token
		if ev.Done {
			final = ev
		}
	}
	if text != "I will read both" {
		t.Errorf("the words the model wrote are kept, got %q", text)
	}
	if final.Stop != llm.StopLength {
		t.Errorf("stop = %q, want %q", final.Stop, llm.StopLength)
	}
	if len(final.ToolCalls) != 1 || final.ToolCalls[0].ID != "call_1" {
		t.Errorf("the finished call survives and half a JSON object does not, got %+v", final.ToolCalls)
	}
}

// A response the API filtered fails the turn and says why, after the words
// that had already streamed.
func TestResponses_AFilteredResponseIsAFailure(t *testing.T) {
	events := []string{
		`data: {"type":"response.output_text.delta","delta":"half"}`,
		`data: {"type":"response.incomplete","response":{"status":"incomplete","incomplete_details":{"reason":"content_filter"},"output":[],"usage":{"input_tokens":10,"output_tokens":2}}}`,
	}
	p := newTestResponses(responsesServer(t, events, nil).URL, "gpt-5")
	ch, err := p.StreamCompletion(context.Background(), []llm.Message{{Role: llm.RoleUser, Content: "hi"}}, llm.CompletionOpts{})
	if err != nil {
		t.Fatal(err)
	}
	var text string
	var final llm.StreamEvent
	for ev := range ch {
		text += ev.Token
		if ev.Done {
			final = ev
		}
	}
	if text != "half" {
		t.Errorf("the words before the filter still stream: %q", text)
	}
	if final.Err == nil || !strings.Contains(final.Err.Error(), "declined by the model's safety system (content_filter)") {
		t.Fatalf("a filtered response is a failure naming the reason: %+v", final)
	}
	if !errors.Is(final.Err, failure.ErrDeclined) {
		t.Errorf("the failure is the declined class: %v", final.Err)
	}
}

// TestOpenAIResponses_ReplaysOnlyTheCurrentChain: this API's own guidance is
// to pass back the reasoning items since the last user message and no more —
// outside its newest models an earlier turn's reasoning is not rendered into
// the sample at all, so sending it buys the model nothing and is paid for.
func TestOpenAIResponses_ReplaysOnlyTheCurrentChain(t *testing.T) {
	var got responsesRequest
	srv := responsesServer(t, []string{
		`data: {"type":"response.completed","response":{"status":"completed","output":[]}}`,
	}, &got)

	sealed := func(id string) []llm.ReasoningBlock {
		return []llm.ReasoningBlock{{Signature: id, Redacted: "sealed-" + id}}
	}
	p := newTestResponses(srv.URL, "gpt-5.6-terra")
	ch, err := p.StreamCompletion(context.Background(), []llm.Message{
		{Role: llm.RoleUser, Content: "list files"},
		{Role: llm.RoleAssistant, Reasoning: sealed("rs_old"), ToolCalls: []llm.ToolCall{{ID: "call_1", Name: "bash", Arguments: "{}"}}},
		{Role: llm.RoleTool, ToolCallID: "call_1", Content: "go.mod"},
		{Role: llm.RoleAssistant, Content: "one file", Reasoning: sealed("rs_answer")},
		{Role: llm.RoleUser, Content: "read it"},
		{Role: llm.RoleAssistant, Reasoning: sealed("rs_now"), ToolCalls: []llm.ToolCall{{ID: "call_2", Name: "bash", Arguments: "{}"}}},
		{Role: llm.RoleTool, ToolCallID: "call_2", Content: "module acme"},
	}, llm.CompletionOpts{Effort: effort.High})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if _, _, _, err := llmtest.Drain(t, ch); err != nil {
		t.Fatalf("unexpected stream error: %v", err)
	}

	var ids []string
	for _, item := range got.Input {
		if item.Type == "reasoning" {
			ids = append(ids, item.ID)
		}
	}
	if len(ids) != 1 || ids[0] != "rs_now" {
		t.Fatalf("only the current chain's reasoning goes back, got %v", ids)
	}
}
