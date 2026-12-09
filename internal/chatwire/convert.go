package chatwire

import (
	"encoding/json"

	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/attachment"
)

// Message is one turn as the wire carries it.
type Message struct {
	Role string
	// Text is the turn's words, sent as a string. It is not sent when Parts
	// is, or on an assistant turn that only called tools.
	Text string
	// Parts is a turn that mixes pictures or documents with its words.
	Parts      []Part
	ToolCalls  []ToolCall
	ToolCallID string
}

// MarshalJSON writes the content the way the API documents it: required,
// except on an assistant turn that carries tool calls and no text, where it is
// left out; a string, or an array of parts for a mixed turn.
func (m Message) MarshalJSON() ([]byte, error) {
	wire := struct {
		Role       string     `json:"role"`
		Content    any        `json:"content,omitempty"`
		ToolCalls  []ToolCall `json:"tool_calls,omitempty"`
		ToolCallID string     `json:"tool_call_id,omitempty"`
	}{Role: m.Role, ToolCalls: m.ToolCalls, ToolCallID: m.ToolCallID}
	switch {
	case len(m.Parts) > 0:
		wire.Content = m.Parts
	case m.Text == "" && m.Role == string(llm.RoleAssistant) && len(m.ToolCalls) > 0:
	default:
		wire.Content = m.Text
	}
	return json.Marshal(wire)
}

// Part is one piece of a mixed turn.
type Part struct {
	Type     string    `json:"type"`
	Text     string    `json:"text,omitempty"`
	ImageURL *ImageURL `json:"image_url,omitempty"`
}

// ImageURL is a picture as a URL, which for an attachment is a data URL.
type ImageURL struct {
	URL string `json:"url"`
}

// ToolCall is a call the assistant made, replayed on the next request.
type ToolCall struct {
	ID       string   `json:"id"`
	Type     string   `json:"type"`
	Function Function `json:"function"`
}

// Function is the called function's name and its arguments as the model wrote
// them.
type Function struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

// Tool is a function the model may call.
type Tool struct {
	Type     string         `json:"type"`
	Function ToolDefinition `json:"function"`
}

// ToolDefinition describes a function. The parameters are left out when the
// tool has none, which the API documents as optional.
type ToolDefinition struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parameters,omitempty"`
}

// Tools is the offered tools as the wire carries them.
func Tools(tools []llm.Tool) []Tool {
	out := make([]Tool, len(tools))
	for i, t := range tools {
		out[i] = Tool{
			Type:     "function",
			Function: ToolDefinition{Name: t.Name, Description: t.Description, Parameters: t.Parameters},
		}
	}
	return out
}

// Messages is the conversation as the wire carries it.
func Messages(msgs []llm.Message) []Message {
	out := make([]Message, len(msgs))
	for i, m := range msgs {
		msg := Message{Role: string(m.Role), Text: m.Content, ToolCallID: m.ToolCallID}
		for _, tc := range m.ToolCalls {
			args := tc.Arguments
			if args == "" {
				args = "{}"
			}
			msg.ToolCalls = append(msg.ToolCalls, ToolCall{
				ID:       tc.ID,
				Type:     "function",
				Function: Function{Name: tc.Name, Arguments: args},
			})
		}
		// A mixed turn is a parts array, which carries the words too.
		if parts := attachmentParts(m); len(parts) > 0 {
			msg.Text, msg.Parts = "", parts
		}
		out[i] = msg
	}
	return out
}

// attachmentParts renders a message's attachments as chat-completion content
// parts, with the sentence last. It returns nil when there is nothing to
// attach, which is what keeps ordinary messages on the plain string form.
// Chat completions can take an image but not a document, so a PDF degrades to
// the shared text note rather than disappearing.
//
// A recording degrades too, for the same reason a document does: the part the
// endpoint takes for one is not spelled here, so a session is told in words
// what it is not being sent. The Responses API is the OpenAI path that carries
// a recording.
//
// A tool result is text here whatever it carries. This dialect's tool message
// is a string and rejects a parts array, so a reader that found an image
// leaves this provider the notice it wrote — the whole request would fail
// otherwise, over a picture nobody asked for.
func attachmentParts(m llm.Message) []Part {
	if len(m.Attachments) == 0 || m.Role == llm.RoleTool {
		return nil
	}
	var parts []Part
	for _, a := range m.Attachments {
		// Each part is led by its label, so a handle in the sentence names
		// the part it stands over (Attachment.Label).
		parts = append(parts, Part{Type: "text", Text: a.Label()})
		if a.Kind == attachment.Image {
			parts = append(parts, Part{Type: "image_url", ImageURL: &ImageURL{URL: a.DataURL()}})
			continue
		}
		parts = append(parts, Part{Type: "text", Text: a.AsText()})
	}
	if m.Content != "" {
		parts = append(parts, Part{Type: "text", Text: m.Content})
	}
	return parts
}
