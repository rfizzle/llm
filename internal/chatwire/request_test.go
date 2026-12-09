package chatwire

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"

	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/attachment"
	"github.com/rfizzle/llm/internal/llmtest"
)

func wire(t *testing.T, v any) map[string]any {
	t.Helper()
	raw, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	var out map[string]any
	if err := json.Unmarshal(raw, &out); err != nil {
		t.Fatal(err)
	}
	return out
}

// The content is required except on an assistant turn that only called tools,
// and an empty one is sent as an empty string: the keys a turn carries are
// the API's documented ones, not whatever a zero value would omit.
func TestMessages_ContentIsRequiredExceptOnACallsOnlyAssistantTurn(t *testing.T) {
	for _, tc := range []struct {
		name string
		msg  llm.Message
		want map[string]any
	}{
		{"an empty user turn", llm.Message{Role: llm.RoleUser}, map[string]any{"role": "user", "content": ""}},
		{"an empty assistant turn", llm.Message{Role: llm.RoleAssistant}, map[string]any{"role": "assistant", "content": ""}},
		{"an empty tool result", llm.Message{Role: llm.RoleTool, ToolCallID: "c1"}, map[string]any{"role": "tool", "tool_call_id": "c1", "content": ""}},
		{"calls and no words", llm.Message{Role: llm.RoleAssistant, ToolCalls: []llm.ToolCall{{ID: "c1", Name: "f", Arguments: `{"a":1}`}}},
			map[string]any{"role": "assistant", "tool_calls": []any{map[string]any{"id": "c1", "type": "function", "function": map[string]any{"name": "f", "arguments": `{"a":1}`}}}}},
		{"calls and words", llm.Message{Role: llm.RoleAssistant, Content: "on it", ToolCalls: []llm.ToolCall{{ID: "c1", Name: "f", Arguments: `{}`}}},
			map[string]any{"role": "assistant", "content": "on it", "tool_calls": []any{map[string]any{"id": "c1", "type": "function", "function": map[string]any{"name": "f", "arguments": `{}`}}}}},
		{"a call with no arguments sends an empty object", llm.Message{Role: llm.RoleAssistant, ToolCalls: []llm.ToolCall{{ID: "c1", Name: "f"}}},
			map[string]any{"role": "assistant", "tool_calls": []any{map[string]any{"id": "c1", "type": "function", "function": map[string]any{"name": "f", "arguments": "{}"}}}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := wire(t, Messages([]llm.Message{tc.msg})[0])
			if !reflect.DeepEqual(got, tc.want) {
				t.Errorf("wire = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestMessages_AMixedTurnIsAPartsArrayAndNoString(t *testing.T) {
	got := wire(t, Messages([]llm.Message{{Role: llm.RoleUser, Content: "look", Attachments: []attachment.Attachment{llmtest.PNG}}})[0])
	parts, ok := got["content"].([]any)
	if !ok || len(parts) != 3 {
		t.Fatalf("content = %v, want label, image, sentence", got["content"])
	}
	image := parts[1].(map[string]any)
	if image["type"] != "image_url" || image["image_url"].(map[string]any)["url"] != llmtest.PNG.DataURL() {
		t.Errorf("image part = %v", image)
	}
	if last := parts[2].(map[string]any); last["type"] != "text" || last["text"] != "look" {
		t.Errorf("the sentence should come last, got %v", last)
	}
	plain := wire(t, Messages([]llm.Message{{Role: llm.RoleUser, Content: "hi"}})[0])
	if plain["content"] != "hi" {
		t.Errorf("a plain turn stays a string, got %v", plain["content"])
	}
}

func TestMessages_ARecordingDegradesToANote(t *testing.T) {
	got := wire(t, Messages([]llm.Message{{Role: llm.RoleUser, Content: "listen", Attachments: []attachment.Attachment{llmtest.MP3}}})[0])
	parts := got["content"].([]any)
	if len(parts) != 3 {
		t.Fatalf("parts = %v", parts)
	}
	note := parts[1].(map[string]any)
	if note["type"] != "text" || !strings.Contains(note["text"].(string), "could not be sent") || !strings.Contains(note["text"].(string), "memo.mp3") {
		t.Errorf("fallback part = %v", note)
	}
}

func TestMessages_AToolResultIsTextWhateverItCarries(t *testing.T) {
	got := wire(t, Messages([]llm.Message{{Role: llm.RoleTool, ToolCallID: "c", Content: "out", Attachments: []attachment.Attachment{llmtest.PNG}}})[0])
	if got["content"] != "out" {
		t.Errorf("content = %v", got["content"])
	}
}

func TestTools_ParametersAreLeftOutWhenThereAreNone(t *testing.T) {
	got := wire(t, Tools([]llm.Tool{{Name: "now"}})[0])
	want := map[string]any{"type": "function", "function": map[string]any{"name": "now"}}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("wire = %v, want %v", got, want)
	}
	got = wire(t, Tools(llmtest.PinTools)[0])
	if !reflect.DeepEqual([]any{got}, llmtest.PinWireTools()) {
		t.Errorf("wire = %v", got)
	}
}

func TestNewRequest_ATemperatureTheCallerSetIsSentZeroIncluded(t *testing.T) {
	zero, warm := 0.0, 0.7
	for _, tc := range []struct {
		name string
		temp *float64
		want any
	}{{"none", nil, nil}, {"zero", &zero, 0.0}, {"warm", &warm, 0.7}} {
		t.Run(tc.name, func(t *testing.T) {
			got := wire(t, NewRequest("m", nil, llm.CompletionOpts{Temperature: tc.temp}))
			if got["temperature"] != tc.want {
				t.Errorf("temperature = %v, want %v", got["temperature"], tc.want)
			}
			if got["stream"] != true || !reflect.DeepEqual(got["stream_options"], map[string]any{"include_usage": true}) {
				t.Errorf("stream = %v, options = %v", got["stream"], got["stream_options"])
			}
		})
	}
}

// Every role converts, and a call carries the id, name and arguments it was
// made with, in the order it was made.
func TestMessages_EveryRoleAndEveryCallConvert(t *testing.T) {
	got := Messages([]llm.Message{
		{Role: llm.RoleSystem, Content: "you are helpful"},
		{Role: llm.RoleUser, Content: "read my file"},
		{Role: llm.RoleAssistant, ToolCalls: []llm.ToolCall{
			{ID: "call_1", Name: "read_file", Arguments: `{"path":"/tmp/test.go"}`},
			{ID: "call_2", Name: "list_directory", Arguments: `{"path":"."}`},
		}},
		{Role: llm.RoleTool, Content: "package main", ToolCallID: "call_1"},
	})
	if len(got) != 4 {
		t.Fatalf("got %d messages", len(got))
	}
	for i, want := range []map[string]any{
		{"role": "system", "content": "you are helpful"},
		{"role": "user", "content": "read my file"},
		{"role": "assistant", "tool_calls": []any{
			map[string]any{"id": "call_1", "type": "function", "function": map[string]any{"name": "read_file", "arguments": `{"path":"/tmp/test.go"}`}},
			map[string]any{"id": "call_2", "type": "function", "function": map[string]any{"name": "list_directory", "arguments": `{"path":"."}`}},
		}},
		{"role": "tool", "tool_call_id": "call_1", "content": "package main"},
	} {
		if g := wire(t, got[i]); !reflect.DeepEqual(g, want) {
			t.Errorf("message %d = %v, want %v", i, g, want)
		}
	}
}

// Each attachment is led by the label that says what it is, then its bytes or
// its text form, and the sentence comes last.
func TestMessages_LabelLeadsEachAttachment(t *testing.T) {
	for _, tc := range llmtest.LabelledCases(t) {
		t.Run(tc.Name, func(t *testing.T) {
			got := wire(t, Messages([]llm.Message{{
				Role: llm.RoleUser, Content: tc.Att.Handle + " shows it", Attachments: []attachment.Attachment{tc.Att},
			}})[0])
			parts, _ := got["content"].([]any)
			if len(parts) != 3 {
				t.Fatalf("got %v, want label, bytes, sentence", got["content"])
			}
			label, body, sentence := parts[0].(map[string]any), parts[1].(map[string]any), parts[2].(map[string]any)
			if label["type"] != "text" || label["text"] != tc.Label {
				t.Fatalf("first part = %v, want the label %q", label, tc.Label)
			}
			if tc.Att.Kind == attachment.Image {
				if body["type"] != "image_url" {
					t.Fatalf("the picture should follow its label, got %v", body)
				}
			} else if body["type"] != "text" || body["text"] != tc.Att.AsText() {
				t.Fatalf("second part = %v, want the attachment's text form", body)
			}
			if sentence["text"] != tc.Att.Handle+" shows it" {
				t.Fatalf("the sentence should come last, got %v", sentence)
			}
		})
	}
}
