package openrouter

import (
	"testing"

	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/effort"
	"github.com/rfizzle/llm/internal/llmtest"
)

var chatDialect = llmtest.ChatDialect{
	New: func(opts llm.ResolveOpts) (llm.Provider, error) {
		p, err := New(opts)
		if err != nil {
			return nil, err
		}
		return p, nil
	},
}

func TestChatWire(t *testing.T) { llmtest.PinChatWire(t, chatDialect) }

func TestChatRequest_WholeRequest(t *testing.T) {
	temp := 0.7
	got := llmtest.ChatRequestMap(t, chatDialect, llm.CompletionOpts{
		Model:       "openai/gpt-5.4",
		Temperature: &temp,
		MaxTokens:   100,
		Effort:      effort.High,
		Tools:       llmtest.PinTools,
		ToolChoice:  llm.ToolChoiceAuto,
	}, llmtest.PinMessages)
	// The cache marks the gateway transport adds go on Anthropic-routed
	// models; an OpenAI-routed one is sent as it was written.
	llmtest.WantRequest(t, got, map[string]any{
		"model":                 "openai/gpt-5.4",
		"messages":              llmtest.PinWireMessages(),
		"stream":                true,
		"stream_options":        map[string]any{"include_usage": true},
		"temperature":           0.7,
		"max_completion_tokens": float64(100),
		"reasoning_effort":      "high",
		"tools":                 llmtest.PinWireTools(),
		"tool_choice":           "auto",
	})
}

func TestChatFixes(t *testing.T) { llmtest.PinChatFixes(t, chatDialect) }
