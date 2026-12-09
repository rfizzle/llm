package compat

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
	KeyOptional: true,
}

func TestChatWire(t *testing.T) { llmtest.PinChatWire(t, chatDialect) }

// A model nothing describes keeps the ceiling field every local runtime has
// always taken, and gets no reasoning field.
func TestChatRequest_WholeRequestOnAnUnknownModel(t *testing.T) {
	temp := 0.7
	got := llmtest.ChatRequestMap(t, chatDialect, llm.CompletionOpts{
		Model:       "llama3",
		Temperature: &temp,
		MaxTokens:   100,
		Effort:      effort.High,
		Tools:       llmtest.PinTools,
		ToolChoice:  llm.ToolChoiceAuto,
	}, llmtest.PinMessages)
	llmtest.WantRequest(t, got, map[string]any{
		"model":          "llama3",
		"messages":       llmtest.PinWireMessages(),
		"stream":         true,
		"stream_options": map[string]any{"include_usage": true},
		"temperature":    0.7,
		"max_tokens":     float64(100),
		"tools":          llmtest.PinWireTools(),
		"tool_choice":    "auto",
	})
}

// A model described as reasoning takes the new ceiling field and an effort.
func TestChatRequest_WholeRequestOnAReasoningModel(t *testing.T) {
	got := llmtest.ChatRequestMap(t, chatDialect, llm.CompletionOpts{
		Model:     "gpt-5.4",
		MaxTokens: 100,
		Effort:    effort.High,
		Tools:     llmtest.PinTools,
	}, llmtest.PinMessages)
	llmtest.WantRequest(t, got, map[string]any{
		"model":                 "gpt-5.4",
		"messages":              llmtest.PinWireMessages(),
		"stream":                true,
		"stream_options":        map[string]any{"include_usage": true},
		"max_completion_tokens": float64(100),
		"reasoning_effort":      "high",
		"tools":                 llmtest.PinWireTools(),
	})
}

func TestChatFixes(t *testing.T) { llmtest.PinChatFixes(t, chatDialect) }
