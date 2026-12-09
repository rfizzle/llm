package openai

import (
	"strings"
	"testing"

	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/effort"
	"github.com/rfizzle/llm/internal/llmtest"
)

var chatDialect = llmtest.ChatDialect{
	New: func(opts llm.ResolveOpts) (llm.Provider, error) {
		p, err := NewChat(opts)
		if err != nil {
			return nil, err
		}
		return p, nil
	},
}

func TestChatWire(t *testing.T) { llmtest.PinChatWire(t, chatDialect) }

// The whole request a turn sends, field for field. A field the plan leaves
// out is as much a part of the pin as one it sends.
func TestChatRequest_WholeRequestOnAnOlderModel(t *testing.T) {
	temp := 0.7
	got := llmtest.ChatRequestMap(t, chatDialect, llm.CompletionOpts{
		Model:       "gpt-4.1",
		Temperature: &temp,
		MaxTokens:   100,
		Tools:       llmtest.PinTools,
		ToolChoice:  llm.ToolChoiceAuto,
	}, llmtest.PinMessages)
	llmtest.WantRequest(t, got, map[string]any{
		"model":                 "gpt-4.1",
		"messages":              llmtest.PinWireMessages(),
		"stream":                true,
		"stream_options":        map[string]any{"include_usage": true},
		"temperature":           0.7,
		"max_completion_tokens": float64(100),
		"tools":                 llmtest.PinWireTools(),
		"tool_choice":           "auto",
	})
}

func TestChatRequest_WholeRequestOnGPT56(t *testing.T) {
	got := llmtest.ChatRequestMap(t, chatDialect, llm.CompletionOpts{
		Model:     "gpt-5.6-terra",
		MaxTokens: 100,
		Effort:    effort.High,
		Tools:     llmtest.PinTools,
	}, llmtest.PinMessages)
	key, _ := got["prompt_cache_key"].(string)
	if !strings.HasPrefix(key, "acme-") {
		t.Errorf("prompt_cache_key = %q", key)
	}
	delete(got, "prompt_cache_key")
	llmtest.WantRequest(t, got, map[string]any{
		"model":                 "gpt-5.6-terra",
		"messages":              llmtest.PinWireMessages(),
		"stream":                true,
		"stream_options":        map[string]any{"include_usage": true},
		"max_completion_tokens": float64(100),
		"reasoning_effort":      "high",
		"verbosity":             "low",
		"tools":                 llmtest.PinWireTools(),
		"prompt_cache_options":  map[string]any{"ttl": "30m"},
	})
}

// What the wire documents as required is sent even where the turn is empty,
// and what it documents as optional is left out where there is nothing to say.
func TestChatRequest_TheDocumentedShapeOfAnEmptyTurn(t *testing.T) {
	zero := 0.0
	got := llmtest.ChatRequestMap(t, chatDialect, llm.CompletionOpts{
		Model:       "gpt-4.1",
		Temperature: &zero,
		Tools:       []llm.Tool{{Name: "now"}},
	}, []llm.Message{
		{Role: llm.RoleUser},
		{Role: llm.RoleAssistant, ToolCalls: []llm.ToolCall{{ID: "c1", Name: "now"}}},
		{Role: llm.RoleTool, ToolCallID: "c1"},
	})
	llmtest.WantRequest(t, got, map[string]any{
		"model": "gpt-4.1",
		"messages": []any{
			map[string]any{"role": "user", "content": ""},
			map[string]any{"role": "assistant", "tool_calls": []any{map[string]any{"id": "c1", "type": "function", "function": map[string]any{"name": "now", "arguments": "{}"}}}},
			map[string]any{"role": "tool", "tool_call_id": "c1", "content": ""},
		},
		"stream":         true,
		"stream_options": map[string]any{"include_usage": true},
		"temperature":    0.0,
		"tools":          []any{map[string]any{"type": "function", "function": map[string]any{"name": "now"}}},
	})
}

func TestChatFixes(t *testing.T) { llmtest.PinChatFixes(t, chatDialect) }
