package chatwire

import (
	"encoding/json"

	"github.com/rfizzle/llm"
)

// Request is a chat-completions request as the wire carries it. A field a
// dialect does not set is omitted rather than sent as a zero value: a
// reasoning model rejects some of them, and a profile rule is the place to
// add back whatever a gateway needs.
type Request struct {
	Model    string    `json:"model"`
	Messages []Message `json:"messages"`
	// MaxTokens and MaxCompletionTokens are the two names of the reply's
	// ceiling; a dialect sets the one its endpoint takes.
	MaxTokens           int             `json:"max_tokens,omitempty"`
	MaxCompletionTokens int             `json:"max_completion_tokens,omitempty"`
	Temperature         *float64        `json:"temperature,omitempty"`
	Stream              bool            `json:"stream"`
	StreamOptions       *StreamOptions  `json:"stream_options,omitempty"`
	ReasoningEffort     string          `json:"reasoning_effort,omitempty"`
	Verbosity           string          `json:"verbosity,omitempty"`
	ResponseFormat      *ResponseFormat `json:"response_format,omitempty"`
	Tools               []Tool          `json:"tools,omitempty"`
	// ToolChoice is a string today: "auto" or "none", the whole set a caller
	// may send. The wire also takes an object naming a function, which
	// nothing here produces.
	ToolChoice string `json:"tool_choice,omitempty"`
	// PromptCacheKey and PromptCacheOptions are the explicit cache steering
	// of the newest OpenAI models.
	PromptCacheKey     string              `json:"prompt_cache_key,omitempty"`
	PromptCacheOptions *PromptCacheOptions `json:"prompt_cache_options,omitempty"`
}

// StreamOptions asks for the usage of the whole round in a chunk of its own.
type StreamOptions struct {
	IncludeUsage bool `json:"include_usage"`
}

// PromptCacheOptions is how long the endpoint keeps the prompt's prefix.
type PromptCacheOptions struct {
	TTL string `json:"ttl"`
}

// ResponseFormat asks for the answer to match a JSON schema.
type ResponseFormat struct {
	Type       string      `json:"type"`
	JSONSchema *JSONSchema `json:"json_schema,omitempty"`
}

// JSONSchema is the schema and the name the endpoint requires for it.
type JSONSchema struct {
	Name   string          `json:"name"`
	Schema json.RawMessage `json:"schema"`
	Strict bool            `json:"strict"`
}

// NewRequest is the part of a request every dialect builds the same way: the
// model, the messages, the stream and the one thing the caller may set
// that every dialect carries, the temperature.
func NewRequest(model string, messages []llm.Message, opts llm.CompletionOpts) *Request {
	req := &Request{
		Model:         model,
		Messages:      Messages(messages),
		Stream:        true,
		StreamOptions: &StreamOptions{IncludeUsage: true},
	}
	// A temperature the caller set is sent, zero included.
	if opts.Temperature != nil {
		t := *opts.Temperature
		req.Temperature = &t
	}
	return req
}
