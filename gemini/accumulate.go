package gemini

import (
	"bytes"
	"cmp"
	"encoding/json"

	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/cache"
)

// accumulator folds the chunks of one reply into what the turn's last event
// carries, and says what each chunk adds to the stream as it goes.
type accumulator struct {
	calls     []llm.ToolCall
	reasoning []llm.ReasoningBlock
	// contentSig is the signature the reply's text carried, the last one when
	// there were several. It can arrive on a chunk with no text.
	contentSig []byte
	usage      *llm.Usage
	stop       llm.StopReason
	// declined names why the API declined, a prompt's block reason or a
	// blocked ending's finish reason, and is empty for a reply it gave.
	declined string
	// started is set by the first chunk. A reply that never had one was not
	// the stream it was asked for.
	started bool
	// dropSignatures reads no signature and keeps no reasoning block, the
	// thinking text still streaming for display (Provider.dropSignatures).
	dropSignatures bool
}

// apply takes one chunk and returns the events it adds, in the order its parts
// came.
func (a *accumulator) apply(c *chunk) []llm.StreamEvent {
	a.started = true
	if c.UsageMetadata != nil {
		a.usage = geminiUsage(c.UsageMetadata)
	}
	if len(c.Candidates) == 0 {
		// A prompt the API refused to answer arrives with the reason and no
		// candidate, and ends the reply as one the model declined.
		if f := c.PromptFeedback; f != nil && f.BlockReason != "" && f.BlockReason != "BLOCK_REASON_UNSPECIFIED" {
			a.stop = llm.StopRefusal
			a.declined = f.BlockReason
		}
		return nil
	}
	cand := c.Candidates[0]
	// The reason rides the candidate and is empty until the last chunk of it,
	// so the latest non-empty one is the answer.
	if cand.FinishReason != "" {
		a.stop = geminiStop(cand.FinishReason)
		a.declined = ""
		if a.stop == llm.StopRefusal {
			a.declined = cand.FinishReason
		}
	}
	if cand.Content == nil {
		return nil
	}
	var events []llm.StreamEvent
	for _, part := range cand.Content.Parts {
		if a.dropSignatures {
			part.ThoughtSignature = nil
		}
		switch {
		case part.FunctionCall != nil:
			call := llm.ToolCall{
				// The Gemini API leaves functionCall.id empty, and a call
				// with no id is one a dropped stream discards (llm's
				// partial.go) and no tool result can be paired with. The id
				// is ours to invent, so we invent one.
				ID:        cmp.Or(part.FunctionCall.ID, nextGeminiCallID()),
				Name:      part.FunctionCall.Name,
				Arguments: string(objectOrEmpty(part.FunctionCall.Args)),
				Signature: encodeSignature(part.ThoughtSignature),
			}
			a.calls = append(a.calls, call)
			// This dialect never sends a call in pieces: the whole
			// functionCall part arrives at once, so the fragment is the
			// arguments entire. It is reported anyway, and in the order the
			// parts came in, so a surface reading fragments sees the same
			// progress here as anywhere else — arriving in one step rather
			// than in a hundred.
			events = append(events, llm.StreamEvent{ToolCallDelta: &llm.ToolCallDelta{ID: call.ID, Arguments: call.Arguments}})
		case part.Thought:
			// Thinking is not the answer: it goes back on the next request as
			// a thought part, and it travels on its own channel rather than as
			// a token, which would have printed the model's thinking as its
			// reply.
			if !a.dropSignatures {
				a.reasoning = appendThought(a.reasoning, part.Text, part.ThoughtSignature)
			}
			if part.Text != "" {
				events = append(events, llm.StreamEvent{Thinking: part.Text})
			}
		case part.InlineData == nil && part.FunctionResponse == nil:
			// A text part, or a chunk with no text that only carries the
			// signature the reply closes with. Media is not carried, so a
			// signature on it is not the text's.
			if len(part.ThoughtSignature) > 0 {
				a.contentSig = part.ThoughtSignature
			}
			if part.Text != "" {
				events = append(events, llm.StreamEvent{Token: part.Text})
			}
		}
	}
	return events
}

// geminiUsage is a chunk's usage in Usage's terms. The tokens the model spent
// thinking are counted apart from the candidates' and billed as output, so they
// are part of the completion. The cached count is left out of the response when
// it is zero, so only a positive one says the field was there.
func geminiUsage(u *usageMetadata) *llm.Usage {
	usage := &llm.Usage{
		PromptTokens:     u.PromptTokenCount,
		CompletionTokens: u.CandidatesTokenCount + u.ThoughtsTokenCount,
		CachedTokens:     u.CachedContentTokenCount,
	}
	if usage.CachedTokens > 0 {
		usage.Reports = cache.FieldCachedContent
	}
	return usage
}

// objectOrEmpty is raw when it is a JSON object, and an empty object when it
// is anything else: a call with no arguments, a null, text that is not JSON.
// Arguments are carried as the model wrote them, and a reader further on is
// owed an object.
func objectOrEmpty(raw json.RawMessage) json.RawMessage {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || trimmed[0] != '{' || !json.Valid(trimmed) {
		return json.RawMessage(`{}`)
	}
	return trimmed
}
