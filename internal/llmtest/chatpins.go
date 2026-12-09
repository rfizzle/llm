package llmtest

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"reflect"
	"strings"
	"sync"
	"testing"

	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/failure"
)

// ChatDialect is one chat-completions dialect as its tests build it: over the
// in-memory client, at the base URL and under the key the suite chooses.
type ChatDialect struct {
	// New builds the dialect's provider from the options the suite sets.
	New func(opts llm.ResolveOpts) (llm.Provider, error)
	// KeyOptional is set for a dialect that sends no Authorization header
	// when it was given no key, instead of refusing to be built.
	KeyOptional bool
}

type sentRequest struct {
	method string
	path   string
	header http.Header
}

// sentTo is a server that records the requests it was sent and answers each
// with status, content type and body.
func sentTo(t *testing.T, status int, contentType, body string) (baseURL string, sent func() []sentRequest) {
	t.Helper()
	var mu sync.Mutex
	var got []sentRequest
	srv := HTTP.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Body != nil {
			_, _ = io.Copy(io.Discard, r.Body)
		}
		mu.Lock()
		got = append(got, sentRequest{method: r.Method, path: r.URL.Path, header: r.Header.Clone()})
		mu.Unlock()
		w.Header().Set("Content-Type", contentType)
		w.WriteHeader(status)
		_, _ = io.WriteString(w, body)
	}))
	t.Cleanup(srv.Close)
	return srv.URL, func() []sentRequest {
		mu.Lock()
		defer mu.Unlock()
		return append([]sentRequest(nil), got...)
	}
}

func (d ChatDialect) build(t *testing.T, baseURL, key string) llm.Provider {
	t.Helper()
	p, err := d.New(llm.ResolveOpts{APIKey: key, BaseURL: baseURL, HTTPClient: HTTP.Client()})
	if err != nil {
		t.Fatal(err)
	}
	return p
}

func turn(t *testing.T, p llm.Provider) (string, *llm.Usage, error) {
	t.Helper()
	ch, err := p.StreamCompletion(context.Background(), []llm.Message{{Role: llm.RoleUser, Content: "hi"}}, llm.CompletionOpts{})
	if err != nil {
		return "", nil, err
	}
	text, _, usage, err := Drain(t, ch)
	return text, usage, err
}

// PinChatWire checks what every chat-completions dialect sends and reads the
// same way: the request line and headers, the join of the base URL, the way a
// refusal is classified, the model list, and the framing of the stream.
func PinChatWire(t *testing.T, d ChatDialect) {
	t.Helper()
	t.Run("request line and headers", d.pinHeaders)
	if d.KeyOptional {
		t.Run("no key sends no Authorization header", d.pinNoKey)
	}
	t.Run("a trailing slash on the base URL is not doubled", d.pinURLJoin)
	t.Run("refusals are classified by status and words", d.pinRefusals)
	t.Run("the model list", d.pinModelList)
	t.Run("stream framing", d.pinFraming)
}

func (d ChatDialect) pinHeaders(t *testing.T) {
	base, sent := sentTo(t, 200, "text/event-stream", "data: [DONE]\n\n")
	_, _, _ = turn(t, d.build(t, base+"/v1", "secret-key"))
	got := sent()
	if len(got) != 1 {
		t.Fatalf("requests = %d, want 1", len(got))
	}
	r := got[0]
	if r.method != http.MethodPost || r.path != "/v1/chat/completions" {
		t.Errorf("sent %s %s", r.method, r.path)
	}
	for name, want := range map[string]string{
		"Authorization": "Bearer secret-key",
		"Content-Type":  "application/json",
		"Accept":        "text/event-stream",
	} {
		if got := r.header.Get(name); got != want {
			t.Errorf("%s = %q, want %q", name, got, want)
		}
	}
}

func (d ChatDialect) pinNoKey(t *testing.T) {
	base, sent := sentTo(t, 200, "text/event-stream", "data: [DONE]\n\n")
	_, _, _ = turn(t, d.build(t, base+"/v1", ""))
	got := sent()
	if len(got) != 1 {
		t.Fatalf("requests = %d, want 1", len(got))
	}
	if _, ok := got[0].header["Authorization"]; ok {
		t.Errorf("Authorization = %q, want none", got[0].header.Get("Authorization"))
	}
}

func (d ChatDialect) pinURLJoin(t *testing.T) {
	for _, suffix := range []string{"/v1", "/v1/"} {
		base, sent := sentTo(t, 200, "text/event-stream", "data: [DONE]\n\n")
		_, _, _ = turn(t, d.build(t, base+suffix, "k"))
		if got := sent(); len(got) != 1 || got[0].path != "/v1/chat/completions" {
			t.Errorf("base %q sent %+v", suffix, got)
		}
	}
}

func (d ChatDialect) pinRefusals(t *testing.T) {
	for _, tc := range []struct {
		name   string
		status int
		body   string
		want   error
		class  failure.Class
	}{
		{"unauthorized", 401, `{"error":{"message":"Incorrect API key provided","type":"invalid_request_error","code":"invalid_api_key"}}`, failure.ErrAuth, failure.ClassAuth},
		{"rate limited", 429, `{"error":{"message":"Rate limit reached for requests","type":"requests","code":"rate_limit_exceeded"}}`, failure.ErrRateLimited, failure.ClassRateLimit},
		{"context length", 400, `{"error":{"message":"This model's maximum context length is 8192 tokens. However, you requested 9000 tokens","type":"invalid_request_error","code":"context_length_exceeded"}}`, failure.ErrContextLength, failure.ClassContextLength},
		{"model not found", 404, `{"error":{"message":"The model ` + "`nope`" + ` does not exist","type":"invalid_request_error","code":"model_not_found"}}`, failure.ErrModelNotFound, failure.ClassModelNotFound},
		{"a body that is not JSON", 401, `<html>denied</html>`, failure.ErrAuth, failure.ClassAuth},
	} {
		t.Run(tc.name, func(t *testing.T) {
			base, _ := sentTo(t, tc.status, "application/json", tc.body)
			_, _, err := turn(t, d.build(t, base+"/v1", "k"))
			var f *failure.Failure
			if !errors.As(err, &f) {
				t.Fatalf("err = %v, want a classified failure", err)
			}
			if !errors.Is(err, tc.want) || f.Class != tc.class || f.Status != tc.status {
				t.Errorf("class %q status %d (%v), want %q status %d", f.Class, f.Status, err, tc.class, tc.status)
			}
		})
	}
}

func (d ChatDialect) pinModelList(t *testing.T) {
	for _, tc := range []struct {
		name string
		body string
		want []string
	}{
		{"ids sorted and the non-chat families dropped", `{"object":"list","data":[{"id":"zeta"},{"id":"text-embedding-3"},{"id":"alpha"},{"id":""}]}`, []string{"alpha", "zeta"}},
		{"nothing listed", `{"object":"list","data":[]}`, []string{}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			base, sent := sentTo(t, 200, "application/json", tc.body)
			p := d.build(t, base+"/v1/", "k")
			lister, ok := p.(interface {
				ListModels(context.Context) ([]string, error)
			})
			if !ok {
				t.Fatal("the provider does not list models")
			}
			got, err := lister.ListModels(context.Background())
			if err != nil {
				t.Fatal(err)
			}
			if len(got) != len(tc.want) || (len(got) > 0 && !reflect.DeepEqual(got, tc.want)) {
				t.Errorf("models = %v, want %v", got, tc.want)
			}
			if reqs := sent(); len(reqs) != 1 || reqs[0].method != http.MethodGet || reqs[0].path != "/v1/models" ||
				reqs[0].header.Get("Authorization") != "Bearer k" {
				t.Errorf("sent %+v", reqs)
			}
		})
	}
}

func (d ChatDialect) pinFraming(t *testing.T) {
	hello := `{"choices":[{"index":0,"delta":{"content":"hel"}}]}`
	lo := `{"choices":[{"index":0,"delta":{"content":"lo"},"finish_reason":"stop"}]}`
	usage := `{"choices":[],"usage":{"prompt_tokens":7,"completion_tokens":2}}`
	for _, tc := range []struct {
		name string
		body string
	}{
		{"the usual stream", "data: " + hello + "\n\ndata: " + lo + "\n\ndata: " + usage + "\n\ndata: [DONE]\n\n"},
		{"no space after the colon", "data:" + hello + "\n\ndata:" + lo + "\n\ndata:" + usage + "\n\ndata:[DONE]\n\n"},
		{"a comment before the first chunk", ": PROCESSING\n\ndata: " + hello + "\n\ndata: " + lo + "\n\ndata: " + usage + "\n\ndata: [DONE]\n\n"},
		{"carriage returns", strings.ReplaceAll("data: "+hello+"\n\ndata: "+lo+"\n\ndata: "+usage+"\n\ndata: [DONE]\n\n", "\n", "\r\n")},
		{"the body ends with no sentinel", "data: " + hello + "\n\ndata: " + lo + "\n\ndata: " + usage + "\n\n"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			base, _ := sentTo(t, 200, "text/event-stream", tc.body)
			text, u, err := turn(t, d.build(t, base+"/v1", "k"))
			if err != nil {
				t.Fatal(err)
			}
			if text != "hello" {
				t.Errorf("text = %q", text)
			}
			if u == nil || u.PromptTokens != 7 || u.CompletionTokens != 2 {
				t.Errorf("usage = %+v", u)
			}
		})
	}
}

// ChatRequestMap is the request a dialect sent for one turn, decoded into a
// map so a field that was not sent is told from one that was sent as zero.
func ChatRequestMap(t *testing.T, d ChatDialect, opts llm.CompletionOpts, messages []llm.Message) map[string]any {
	t.Helper()
	return CaptureChatRequest(t, func(baseURL string) (<-chan llm.StreamEvent, error) {
		p, err := d.New(llm.ResolveOpts{APIKey: "k", BaseURL: baseURL, HTTPClient: HTTP.Client()})
		if err != nil {
			t.Fatal(err)
		}
		return p.StreamCompletion(context.Background(), messages, opts)
	})
}

// PinMessages are the conversation the whole-request pins send: a system
// turn, a user turn, an assistant turn that wrote text and called a tool, one
// that only called a tool, and the tool's result.
var PinMessages = []llm.Message{
	{Role: llm.RoleSystem, Content: "be brief"},
	{Role: llm.RoleUser, Content: "read it"},
	{Role: llm.RoleAssistant, Content: "reading", ToolCalls: []llm.ToolCall{{ID: "call_1", Name: "read_file", Arguments: `{"path":"a"}`}}},
	{Role: llm.RoleAssistant, ToolCalls: []llm.ToolCall{{ID: "call_2", Name: "read_file", Arguments: `{"path":"b"}`}}},
	{Role: llm.RoleTool, ToolCallID: "call_1", Content: "contents of a"},
	{Role: llm.RoleTool, ToolCallID: "call_2", Content: "contents of b"},
}

// PinTools is the one tool the whole-request pins offer.
var PinTools = []llm.Tool{{
	Name:        "read_file",
	Description: "Read a file",
	Parameters:  json.RawMessage(`{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}`),
}}

// PinWireMessages is PinMessages as the wire carries them.
func PinWireMessages() []any {
	call := func(id, args string) map[string]any {
		return map[string]any{"id": id, "type": "function", "function": map[string]any{"name": "read_file", "arguments": args}}
	}
	return []any{
		map[string]any{"role": "system", "content": "be brief"},
		map[string]any{"role": "user", "content": "read it"},
		map[string]any{"role": "assistant", "content": "reading", "tool_calls": []any{call("call_1", `{"path":"a"}`)}},
		map[string]any{"role": "assistant", "tool_calls": []any{call("call_2", `{"path":"b"}`)}},
		map[string]any{"role": "tool", "tool_call_id": "call_1", "content": "contents of a"},
		map[string]any{"role": "tool", "tool_call_id": "call_2", "content": "contents of b"},
	}
}

// PinWireTools is PinTools as the wire carries them.
func PinWireTools() []any {
	return []any{map[string]any{"type": "function", "function": map[string]any{
		"name":        "read_file",
		"description": "Read a file",
		"parameters": map[string]any{
			"type":       "object",
			"properties": map[string]any{"path": map[string]any{"type": "string"}},
			"required":   []any{"path"},
		},
	}}}
}

// WantRequest fails the test unless got is want, field for field.
func WantRequest(t *testing.T, got, want map[string]any) {
	t.Helper()
	if !reflect.DeepEqual(got, want) {
		g, _ := json.MarshalIndent(got, "", " ")
		w, _ := json.MarshalIndent(want, "", " ")
		t.Errorf("request =\n%s\nwant\n%s", g, w)
	}
}
