package anthropic

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"reflect"
	"testing"

	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/attachment"
	"github.com/rfizzle/llm/effort"
	"github.com/rfizzle/llm/failure"
	"github.com/rfizzle/llm/internal/llmtest"
)

// sent is one request as the origin saw it.
type sent struct {
	path   string
	header http.Header
	body   map[string]any
}

// captureRequest runs one turn against an origin that answers with an empty
// reply and returns what the origin was sent.
func captureRequest(t *testing.T, p func(baseURL string) *Provider, msgs []llm.Message, opts llm.CompletionOpts) sent {
	t.Helper()
	var got sent
	srv := llmtest.HTTP.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		got = sent{path: r.URL.Path, header: r.Header.Clone()}
		if err := json.Unmarshal(raw, &got.body); err != nil {
			t.Errorf("the request body is not JSON: %v\n%s", err, raw)
		}
		w.Header().Set("Content-Type", "text/event-stream")
		sseEvent(w, "message_start", `{"type":"message_start","message":{"id":"m","type":"message","role":"assistant","content":[],"model":"claude-opus-5","usage":{"input_tokens":1,"output_tokens":1}}}`)
		sseEvent(w, "message_stop", `{"type":"message_stop"}`)
	}))
	defer srv.Close()

	events, err := p(srv.URL).StreamCompletion(context.Background(), msgs, opts)
	if err != nil {
		t.Fatal(err)
	}
	if _, _, _, err := llmtest.Drain(t, events); err != nil {
		t.Fatalf("the stream failed: %v", err)
	}
	return got
}

// wantJSON decodes a fixture written as JSON text.
func wantJSON(t *testing.T, text string) map[string]any {
	t.Helper()
	var out map[string]any
	if err := json.Unmarshal([]byte(text), &out); err != nil {
		t.Fatalf("the fixture is not JSON: %v", err)
	}
	return out
}

// A request that uses every feature goes out in the shape the Messages API
// documents: the head's marker, the attachments as native blocks, thinking
// replayed ahead of the calls it explains, parallel results in one user turn
// and the markers on the last two messages.
func TestRequest_EveryFeatureOnTheWire(t *testing.T) {
	pdf := attachment.Attachment{Kind: attachment.Document, Name: "spec.pdf", MediaType: "application/pdf", Data: []byte("%PDF")}
	logo := attachment.Attachment{Kind: attachment.Image, Name: "logo.png", MediaType: "image/png", Data: []byte{1, 2, 3}}
	msgs := []llm.Message{
		{Role: llm.RoleSystem, Content: "be helpful"},
		{Role: llm.RoleUser, Content: "check both", Attachments: []attachment.Attachment{llmtest.PNG, pdf}},
		{
			Role:      llm.RoleAssistant,
			Content:   "reading them",
			Reasoning: []llm.ReasoningBlock{{Text: "weighing it", Signature: "sig-1"}, {Redacted: "opaque"}},
			ToolCalls: []llm.ToolCall{
				{ID: "t1", Name: "read_file", Arguments: `{"path":"a"}`},
				{ID: "t2", Name: "read_file", Arguments: `{"path":"b"}`},
			},
		},
		{Role: llm.RoleTool, ToolCallID: "t1", Content: "error: no such file"},
		{Role: llm.RoleTool, ToolCallID: "t2", Content: "b is a picture", Attachments: []attachment.Attachment{logo}},
	}
	opts := llm.CompletionOpts{
		Effort: effort.Medium,
		Tools: []llm.Tool{
			{Name: "read_file", Description: "Read a file", Parameters: json.RawMessage(`{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}`)},
			{Name: "move", Description: "Move it", Parameters: json.RawMessage(`{"properties":{"where":{"$ref":"#/$defs/point"}},"$defs":{"point":{"type":"object"}}}`)},
		},
		ToolChoice: llm.ToolChoiceAuto,
	}

	got := captureRequest(t, func(base string) *Provider {
		return newTestAnthropic(llm.ResolveOpts{APIKey: "sk-test", BaseURL: base})
	}, msgs, opts)

	want := wantJSON(t, `{
		"model": "claude-opus-5",
		"max_tokens": 64000,
		"stream": true,
		"thinking": {"type": "adaptive"},
		"output_config": {"effort": "medium"},
		"tool_choice": {"type": "auto"},
		"system": [{"type": "text", "text": "be helpful", "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
		"tools": [
			{"name": "read_file", "description": "Read a file", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
			{"name": "move", "description": "Move it", "input_schema": {"type": "object", "properties": {"where": {"$ref": "#/$defs/point"}}, "$defs": {"point": {"type": "object"}}}}
		],
		"messages": [
			{"role": "user", "content": [
				{"type": "text", "text": `+quote(llmtest.PNG.Label())+`},
				{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": `+quote(llmtest.PNG.Base64())+`}},
				{"type": "text", "text": `+quote(pdf.Label())+`},
				{"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": `+quote(pdf.Base64())+`}},
				{"type": "text", "text": "check both"}
			]},
			{"role": "assistant", "content": [
				{"type": "thinking", "thinking": "weighing it", "signature": "sig-1"},
				{"type": "redacted_thinking", "data": "opaque"},
				{"type": "text", "text": "reading them"},
				{"type": "tool_use", "id": "t1", "name": "read_file", "input": {"path": "a"}},
				{"type": "tool_use", "id": "t2", "name": "read_file", "input": {"path": "b"}, "cache_control": {"type": "ephemeral", "ttl": "1h"}}
			]},
			{"role": "user", "content": [
				{"type": "tool_result", "tool_use_id": "t1", "is_error": true, "content": [{"type": "text", "text": "error: no such file"}]},
				{"type": "tool_result", "tool_use_id": "t2", "cache_control": {"type": "ephemeral", "ttl": "1h"}, "content": [
					{"type": "text", "text": "b is a picture"},
					{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": `+quote(logo.Base64())+`}}
				]}
			]}
		]
	}`)
	if !reflect.DeepEqual(got.body, want) {
		gotJSON, _ := json.MarshalIndent(got.body, "", "  ")
		wantRaw, _ := json.MarshalIndent(want, "", "  ")
		t.Errorf("the request is not what the API documents:\n got %s\nwant %s", gotJSON, wantRaw)
	}
}

// quote is a string as a JSON literal, for splicing into a fixture.
func quote(s string) string {
	raw, _ := json.Marshal(s)
	return string(raw)
}

// A request that asks for a structured answer carries the schema beside the
// effort, whole, and offers no tool.
func TestRequest_SchemaOnTheWire(t *testing.T) {
	got := captureRequest(t, func(base string) *Provider {
		return newTestAnthropic(llm.ResolveOpts{APIKey: "sk-test", BaseURL: base, CacheTTL: "5m"})
	}, []llm.Message{{Role: llm.RoleUser, Content: "decide"}}, llm.CompletionOpts{
		Effort:         effort.Low,
		MaxTokens:      1000,
		ResponseSchema: &llm.ResponseSchema{Name: "verdict", Schema: json.RawMessage(`{"type":"object","additionalProperties":false}`)},
	})

	want := wantJSON(t, `{
		"model": "claude-opus-5",
		"max_tokens": 1000,
		"stream": true,
		"thinking": {"type": "adaptive"},
		"output_config": {"effort": "low", "format": {"type": "json_schema", "schema": {"type": "object", "additionalProperties": false}}},
		"messages": [
			{"role": "user", "content": [{"type": "text", "text": "decide", "cache_control": {"type": "ephemeral", "ttl": "5m"}}]}
		]
	}`)
	if !reflect.DeepEqual(got.body, want) {
		gotJSON, _ := json.MarshalIndent(got.body, "", "  ")
		wantRaw, _ := json.MarshalIndent(want, "", "  ")
		t.Errorf("the request is not what the API documents:\n got %s\nwant %s", gotJSON, wantRaw)
	}
}

// Three headers say who is asking and what dialect is spoken. The key rides
// x-api-key, never an Authorization header.
func TestRequest_Headers(t *testing.T) {
	got := captureRequest(t, func(base string) *Provider {
		return newTestAnthropic(llm.ResolveOpts{APIKey: "sk-test-key", BaseURL: base})
	}, []llm.Message{{Role: llm.RoleUser, Content: "hi"}}, llm.CompletionOpts{})

	for name, want := range map[string]string{
		"Anthropic-Version": "2023-06-01",
		"X-Api-Key":         "sk-test-key",
		"Content-Type":      "application/json",
		"Accept":            "text/event-stream",
	} {
		if v := got.header.Get(name); v != want {
			t.Errorf("%s = %q, want %q", name, v, want)
		}
	}
	if v := got.header.Get("Authorization"); v != "" {
		t.Errorf("the key belongs in x-api-key, got Authorization %q", v)
	}
}

// The endpoint is the base with the Messages path joined on, whether the base
// names a path of its own or ends in a slash.
func TestRequest_BaseURLJoining(t *testing.T) {
	for _, tc := range []struct{ suffix, wantPath string }{
		{"", "/v1/messages"},
		{"/", "/v1/messages"},
		{"/gateway", "/gateway/v1/messages"},
		{"/gateway/", "/gateway/v1/messages"},
	} {
		t.Run(tc.suffix, func(t *testing.T) {
			got := captureRequest(t, func(base string) *Provider {
				return newTestAnthropic(llm.ResolveOpts{APIKey: "sk-test", BaseURL: base + tc.suffix})
			}, []llm.Message{{Role: llm.RoleUser, Content: "hi"}}, llm.CompletionOpts{})
			if got.path != tc.wantPath {
				t.Errorf("path = %q, want %q", got.path, tc.wantPath)
			}
		})
	}
}

// A refusal arrives as a classified failure whatever the status, with the
// message the API wrote.
func TestFailure_FromTheStatus(t *testing.T) {
	for _, tc := range []struct {
		name   string
		status int
		body   string
		want   failure.Class
	}{
		{"unauthorised", 401, `{"type":"error","error":{"type":"authentication_error","message":"invalid x-api-key"}}`, failure.ClassAuth},
		{"rate limited", 429, `{"type":"error","error":{"type":"rate_limit_error","message":"Number of request tokens has exceeded your per-minute rate limit"}}`, failure.ClassRateLimit},
		{"overloaded", 529, `{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}`, failure.ClassOverloaded},
		{"out of credit", 400, `{"type":"error","error":{"type":"invalid_request_error","message":"Your credit balance is too low to access the API"}}`, failure.ClassQuota},
		{"prompt too long", 400, `{"type":"error","error":{"type":"invalid_request_error","message":"prompt is too long: 210000 tokens > 200000"}}`, failure.ClassContextLength},
		{"unknown model", 404, `{"type":"error","error":{"type":"not_found_error","message":"model: claude-x"}}`, failure.ClassModelNotFound},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srv := llmtest.HTTP.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(tc.status)
				_, _ = io.WriteString(w, tc.body)
			}))
			defer srv.Close()

			p := newTestAnthropic(llm.ResolveOpts{APIKey: "sk-test", BaseURL: srv.URL})
			events, err := p.StreamCompletion(context.Background(), []llm.Message{{Role: llm.RoleUser, Content: "hi"}}, llm.CompletionOpts{})
			if err != nil {
				t.Fatal(err)
			}
			_, _, _, streamErr := llmtest.Drain(t, events)
			f, ok := failure.As(streamErr)
			if !ok {
				t.Fatalf("the failure is not classified: %v", streamErr)
			}
			if f.Class != tc.want {
				t.Errorf("class = %q, want %q (message %q)", f.Class, tc.want, f.Message)
			}
			if f.Status != tc.status {
				t.Errorf("status = %d, want %d", f.Status, tc.status)
			}
			var envelope struct {
				Error struct {
					Message string `json:"message"`
				} `json:"error"`
			}
			_ = json.Unmarshal([]byte(tc.body), &envelope)
			if f.Message != envelope.Error.Message {
				t.Errorf("message = %q, want the API's own %q", f.Message, envelope.Error.Message)
			}
		})
	}
}

// A gateway that authenticates some other way is built with no key, and sends
// none: not an empty header, and not whatever key the environment holds.
func TestRequest_NoKeyNoHeader(t *testing.T) {
	t.Setenv("ANTHROPIC_API_KEY", "sk-from-the-environment")
	got := captureRequest(t, func(base string) *Provider {
		return NewWith(Config{HTTPClient: llmtest.HTTP.Client(), BaseURL: base})
	}, []llm.Message{{Role: llm.RoleUser, Content: "hi"}}, llm.CompletionOpts{})

	if _, ok := got.header["X-Api-Key"]; ok {
		t.Errorf("a provider built with no key must send none, got %q", got.header.Get("X-Api-Key"))
	}
	if v := got.header.Get("Authorization"); v != "" {
		t.Errorf("Authorization = %q, want none", v)
	}
}

// The API's own rules for what a request may carry are kept by the converter,
// so a history that would otherwise be refused goes out whole: arguments that
// are not an object are an empty one, a result with no words has no empty
// text block, a flag that says nothing is not sent, and a schema that names
// no type is an object.
func TestRequest_WhatTheAPIWouldRefuseIsNotSent(t *testing.T) {
	msgs := []llm.Message{
		{Role: llm.RoleUser, Content: "go"},
		{Role: llm.RoleAssistant, ToolCalls: []llm.ToolCall{
			{ID: "t1", Name: "a", Arguments: "not json"},
			{ID: "t2", Name: "b", Arguments: ""},
			{ID: "t3", Name: "c", Arguments: "[1]"},
		}},
		{Role: llm.RoleTool, ToolCallID: "t1", Content: ""},
		{Role: llm.RoleTool, ToolCallID: "t2", Content: "ok"},
		{Role: llm.RoleTool, ToolCallID: "t3", Content: "error: no"},
	}
	opts := llm.CompletionOpts{Tools: []llm.Tool{
		{Name: "bare", Parameters: json.RawMessage(`{"properties":{}}`)},
		{Name: "broken", Description: "d", Parameters: json.RawMessage(`nope`)},
	}}
	got := captureRequest(t, func(base string) *Provider {
		return newTestAnthropic(llm.ResolveOpts{APIKey: "sk-test", BaseURL: base})
	}, msgs, opts)

	if _, ok := got.body["output_config"]; ok {
		t.Errorf("an output configuration with nothing in it is not sent, got %v", got.body["output_config"])
	}
	want := wantJSON(t, `{
		"tools": [
			{"name": "bare", "input_schema": {"type": "object", "properties": {}}},
			{"name": "broken", "description": "d", "input_schema": {"type": "object"}}
		],
		"messages": [
			{"role": "user", "content": [{"type": "text", "text": "go"}]},
			{"role": "assistant", "content": [
				{"type": "tool_use", "id": "t1", "name": "a", "input": {}},
				{"type": "tool_use", "id": "t2", "name": "b", "input": {}},
				{"type": "tool_use", "id": "t3", "name": "c", "input": {}, "cache_control": {"type": "ephemeral", "ttl": "1h"}}
			]},
			{"role": "user", "content": [
				{"type": "tool_result", "tool_use_id": "t1"},
				{"type": "tool_result", "tool_use_id": "t2", "content": [{"type": "text", "text": "ok"}]},
				{"type": "tool_result", "tool_use_id": "t3", "is_error": true, "content": [{"type": "text", "text": "error: no"}],
					"cache_control": {"type": "ephemeral", "ttl": "1h"}}
			]}
		]
	}`)
	for _, key := range []string{"tools", "messages"} {
		if !reflect.DeepEqual(got.body[key], want[key]) {
			gotJSON, _ := json.MarshalIndent(got.body[key], "", "  ")
			wantRaw, _ := json.MarshalIndent(want[key], "", "  ")
			t.Errorf("%s:\n got %s\nwant %s", key, gotJSON, wantRaw)
		}
	}
}

// A message that is nothing but its attachments still has a block to say so,
// and one that is nothing at all keeps the single empty block it always had:
// the API refuses a message with no content, and the turn is the caller's to
// have sent.
func TestRequest_AnEmptyUserTurnKeepsOneBlock(t *testing.T) {
	got := captureRequest(t, func(base string) *Provider {
		return newTestAnthropic(llm.ResolveOpts{APIKey: "sk-test", BaseURL: base})
	}, []llm.Message{{Role: llm.RoleUser}}, llm.CompletionOpts{})

	msgs, _ := got.body["messages"].([]any)
	if len(msgs) != 1 {
		t.Fatalf("messages = %v", got.body["messages"])
	}
	content, _ := msgs[0].(map[string]any)["content"].([]any)
	if len(content) != 1 {
		t.Fatalf("content = %v, want one block", content)
	}
}
