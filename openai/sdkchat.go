package openai

import (
	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/attachment"
	openai "github.com/sashabaranov/go-openai"
)

// The converters below are the SDK-typed ones the compatible endpoints and
// OpenRouter still send through; the chat dialect here speaks the wire itself.

func ChatTools(tools []llm.Tool) []openai.Tool {
	out := make([]openai.Tool, len(tools))
	for i, t := range tools {
		out[i] = openai.Tool{
			Type: openai.ToolTypeFunction,
			Function: &openai.FunctionDefinition{
				Name:        t.Name,
				Description: t.Description,
				Parameters:  t.Parameters,
			},
		}
	}
	return out
}

func ChatMessages(msgs []llm.Message) []openai.ChatCompletionMessage {
	out := make([]openai.ChatCompletionMessage, len(msgs))
	for i, m := range msgs {
		msg := openai.ChatCompletionMessage{
			Role:    string(m.Role),
			Content: m.Content,
		}
		if len(m.ToolCalls) > 0 {
			for _, tc := range m.ToolCalls {
				msg.ToolCalls = append(msg.ToolCalls, openai.ToolCall{
					ID:   tc.ID,
					Type: openai.ToolTypeFunction,
					Function: openai.FunctionCall{
						Name:      tc.Name,
						Arguments: tc.Arguments,
					},
				})
			}
		}
		if m.ToolCallID != "" {
			msg.ToolCallID = m.ToolCallID
		}
		// Chat completions carry a mixed message as a parts array, and the
		// two content fields are mutually exclusive — setting both is an SDK
		// error, so Content is cleared once the parts exist.
		if parts := openAIAttachmentParts(m); len(parts) > 0 {
			msg.Content, msg.MultiContent = "", parts
		}
		out[i] = msg
	}
	return out
}

// openAIAttachmentParts renders a message's attachments as chat-completion
// content parts, with the sentence last. It returns nil when there is nothing
// to attach, which is what keeps ordinary messages on the plain string form.
// Chat completions can take an image but not a document, so a PDF degrades to
// the shared text note rather than disappearing.
//
// A recording degrades for a different reason. The endpoint takes one, in a
// part naming a bare base64 body and a format token, but the client the library
// sends this dialect through has no field to put it in — its content part
// carries a text string and an image URL and nothing else — so spelling the
// part would mean marshalling the request and reading its stream by hand.
// The Responses API is the OpenAI path that carries a recording, and a
// session pointed at this one is told in words what it is not being sent.
//
// A tool result is text here whatever it carries. This dialect's tool message
// is a string and rejects a parts array, so a reader that found an image
// leaves this provider the notice it wrote — the whole request would fail
// otherwise, over a picture nobody asked for.
func openAIAttachmentParts(m llm.Message) []openai.ChatMessagePart {
	if len(m.Attachments) == 0 || m.Role == llm.RoleTool {
		return nil
	}
	var parts []openai.ChatMessagePart
	for _, a := range m.Attachments {
		// Each part is led by its label, so a handle in the sentence names
		// the part it stands over (Attachment.Label).
		parts = append(parts, openai.ChatMessagePart{
			Type: openai.ChatMessagePartTypeText,
			Text: a.Label(),
		})
		if a.Kind == attachment.Image {
			parts = append(parts, openai.ChatMessagePart{
				Type:     openai.ChatMessagePartTypeImageURL,
				ImageURL: &openai.ChatMessageImageURL{URL: a.DataURL()},
			})
			continue
		}
		parts = append(parts, openai.ChatMessagePart{
			Type: openai.ChatMessagePartTypeText,
			Text: a.AsText(),
		})
	}
	if m.Content != "" {
		parts = append(parts, openai.ChatMessagePart{
			Type: openai.ChatMessagePartTypeText,
			Text: m.Content,
		})
	}
	return parts
}
