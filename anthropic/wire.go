package anthropic

import (
	"bytes"
	"encoding/json"
)

// The Messages API's request, as the API documents it. Each type here is only
// what this backend sends: a field the backend never sets has no place in it.

// messagesRequest is the body of one Messages API call. A streaming call is
// the only kind this backend makes.
type messagesRequest struct {
	Model        string          `json:"model"`
	MaxTokens    int             `json:"max_tokens"`
	Stream       bool            `json:"stream"`
	System       []textBlock     `json:"system,omitempty"`
	Messages     []message       `json:"messages,omitempty"`
	Tools        []tool          `json:"tools,omitempty"`
	ToolChoice   *toolChoice     `json:"tool_choice,omitempty"`
	Thinking     *thinkingConfig `json:"thinking,omitempty"`
	OutputConfig outputConfig    `json:"output_config,omitzero"`
}

// message is one turn of the conversation.
type message struct {
	Role    string         `json:"role"`
	Content []contentBlock `json:"content"`
}

// contentBlock is one block of a message or of a tool's result.
type contentBlock interface {
	// setCacheControl puts a cache marker on the block, and reports false for
	// a block the API takes none on.
	setCacheControl(cc *cacheControl) bool
}

// cacheControl is one prompt-cache marker at a chosen lifetime.
type cacheControl struct {
	Type string `json:"type"`
	TTL  string `json:"ttl,omitempty"`
}

type textBlock struct {
	Type         string        `json:"type"`
	Text         string        `json:"text"`
	CacheControl *cacheControl `json:"cache_control,omitempty"`
}

func newTextBlock(text string) *textBlock { return &textBlock{Type: "text", Text: text} }

func (b *textBlock) setCacheControl(cc *cacheControl) bool { b.CacheControl = cc; return true }

// base64Source is bytes carried inline, as an image or a document.
type base64Source struct {
	Type      string `json:"type"`
	MediaType string `json:"media_type"`
	Data      string `json:"data"`
}

type imageBlock struct {
	Type         string        `json:"type"`
	Source       base64Source  `json:"source"`
	CacheControl *cacheControl `json:"cache_control,omitempty"`
}

func newImageBlock(mediaType, data string) *imageBlock {
	return &imageBlock{Type: "image", Source: base64Source{Type: "base64", MediaType: mediaType, Data: data}}
}

func (b *imageBlock) setCacheControl(cc *cacheControl) bool { b.CacheControl = cc; return true }

type documentBlock struct {
	Type         string        `json:"type"`
	Source       base64Source  `json:"source"`
	CacheControl *cacheControl `json:"cache_control,omitempty"`
}

// newPDFBlock is a PDF carried inline, the one document type the API takes
// this way.
func newPDFBlock(data string) *documentBlock {
	return &documentBlock{Type: "document", Source: base64Source{Type: "base64", MediaType: "application/pdf", Data: data}}
}

func (b *documentBlock) setCacheControl(cc *cacheControl) bool { b.CacheControl = cc; return true }

// toolUseBlock is a call the model made, replayed in the history.
type toolUseBlock struct {
	Type         string          `json:"type"`
	ID           string          `json:"id"`
	Name         string          `json:"name"`
	Input        json.RawMessage `json:"input"`
	CacheControl *cacheControl   `json:"cache_control,omitempty"`
}

// newToolUseBlock is a call with its arguments as the model wrote them. The
// API takes an object there, so arguments that are not one go as an empty
// object rather than as a request it will refuse.
func newToolUseBlock(id, name, arguments string) *toolUseBlock {
	input := bytes.TrimSpace([]byte(arguments))
	if len(input) == 0 || input[0] != '{' || !json.Valid(input) {
		input = []byte("{}")
	}
	return &toolUseBlock{Type: "tool_use", ID: id, Name: name, Input: input}
}

func (b *toolUseBlock) setCacheControl(cc *cacheControl) bool { b.CacheControl = cc; return true }

// toolResultBlock is what a call came to. Its content is text and pictures,
// and is left off a result that had neither.
type toolResultBlock struct {
	Type         string         `json:"type"`
	ToolUseID    string         `json:"tool_use_id"`
	Content      []contentBlock `json:"content,omitempty"`
	IsError      bool           `json:"is_error,omitempty"`
	CacheControl *cacheControl  `json:"cache_control,omitempty"`
}

func (b *toolResultBlock) setCacheControl(cc *cacheControl) bool { b.CacheControl = cc; return true }

// thinkingBlock is the model's reasoning with the signature that proves it
// was the model's. It takes no cache marker.
type thinkingBlock struct {
	Type      string `json:"type"`
	Thinking  string `json:"thinking"`
	Signature string `json:"signature"`
}

func (b *thinkingBlock) setCacheControl(*cacheControl) bool { return false }

// redactedThinkingBlock is reasoning the API returned encrypted. It takes no
// cache marker.
type redactedThinkingBlock struct {
	Type string `json:"type"`
	Data string `json:"data"`
}

func (b *redactedThinkingBlock) setCacheControl(*cacheControl) bool { return false }

// tool is one function offered to the model. Its schema goes out as it was
// written (see anthropicInputSchema).
type tool struct {
	Name        string                     `json:"name"`
	Description string                     `json:"description,omitempty"`
	InputSchema map[string]json.RawMessage `json:"input_schema"`
}

// toolChoice is what the request says about calling a tool.
type toolChoice struct {
	Type string `json:"type"`
}

// thinkingConfig is how the model is asked to think: adaptively, or within a
// token budget.
type thinkingConfig struct {
	Type         string `json:"type"`
	BudgetTokens int    `json:"budget_tokens,omitempty"`
}

// outputConfig carries the reasoning effort and the schema an answer is asked
// to match. It is left off the request when it holds neither.
type outputConfig struct {
	Effort string        `json:"effort,omitempty"`
	Format *outputFormat `json:"format,omitempty"`
}

// outputFormat is a schema the answer must match.
type outputFormat struct {
	Type   string                     `json:"type"`
	Schema map[string]json.RawMessage `json:"schema"`
}
