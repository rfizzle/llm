package anthropic

import (
	"encoding/json"
	"fmt"
	"strings"

	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/internal/sse"
)

// The Messages API's stream, as far as this backend reads it. An event is one
// struct for every name it can carry; a field that name does not use is left
// at its zero value.

// streamEvent is one decoded event.
type streamEvent struct {
	Type         string        `json:"type"`
	Message      *messageStart `json:"message"`
	Index        int           `json:"index"`
	ContentBlock *blockStart   `json:"content_block"`
	Delta        *eventDelta   `json:"delta"`
	Usage        *usage        `json:"usage"`
	Error        *errorBody    `json:"error"`
}

// messageStart is the message as it opens: its usage so far.
type messageStart struct {
	Usage       *usage       `json:"usage"`
	StopReason  string       `json:"stop_reason"`
	StopDetails *stopDetails `json:"stop_details"`
}

// blockStart is a content block as it opens.
type blockStart struct {
	Type      string          `json:"type"`
	ID        string          `json:"id"`
	Name      string          `json:"name"`
	Input     json.RawMessage `json:"input"`
	Thinking  string          `json:"thinking"`
	Signature string          `json:"signature"`
	Data      string          `json:"data"`
}

// eventDelta is the delta of a content block or of the message. The two share
// a key and no field.
type eventDelta struct {
	Type        string       `json:"type"`
	Text        string       `json:"text"`
	Thinking    string       `json:"thinking"`
	Signature   string       `json:"signature"`
	PartialJSON string       `json:"partial_json"`
	StopReason  string       `json:"stop_reason"`
	StopDetails *stopDetails `json:"stop_details"`
}

// stopDetails says why a reply was declined, where the API said.
type stopDetails struct {
	Type        string `json:"type"`
	Category    string `json:"category"`
	Explanation string `json:"explanation"`
}

// usage is the token counts as the API reports them. A field is a pointer
// because a zero the provider sent and a field it left out are different
// answers about the cache.
type usage struct {
	InputTokens              *int           `json:"input_tokens"`
	OutputTokens             *int           `json:"output_tokens"`
	CacheCreationInputTokens *int           `json:"cache_creation_input_tokens"`
	CacheReadInputTokens     *int           `json:"cache_read_input_tokens"`
	CacheCreation            *cacheCreation `json:"cache_creation"`
}

// cacheCreation is what was written to the cache, by lifetime.
type cacheCreation struct {
	Ephemeral5m int `json:"ephemeral_5m_input_tokens"`
	Ephemeral1h int `json:"ephemeral_1h_input_tokens"`
}

// errorBody is the API's account of a refusal, on an error event and on an
// error response alike.
type errorBody struct {
	Type    string `json:"type"`
	Message string `json:"message"`
}

// accBlock is one content block as the stream has built it so far.
type accBlock struct {
	typ        string
	id, name   string
	startInput json.RawMessage
	input      strings.Builder
	thinking   strings.Builder
	signature  strings.Builder
	data       string
	// finalized is set when the block's own stop arrives. Until then what it
	// holds is a fragment.
	finalized bool
}

// accumulator folds a stream's events into the message they describe.
type accumulator struct {
	started    bool
	blocks     []*accBlock
	usage      usage
	stopReason string
	details    stopDetails
}

// progress is what one event added that the caller is shown as it arrives.
type progress struct {
	text     string
	thinking string
	// toolID and arguments are a fragment of a call's arguments, and the id
	// the call was named by when its block opened.
	toolID    string
	arguments string
}

// apply folds one event in. It names what the event added for display, and
// fails on an event that contradicts the message so far.
func (a *accumulator) apply(name string, ev *streamEvent) (progress, error) {
	var p progress
	switch name {
	case "message_start":
		a.started = true
		a.blocks = nil
		a.usage, a.stopReason, a.details = usage{}, "", stopDetails{}
		if m := ev.Message; m != nil {
			if m.Usage != nil {
				a.usage = *m.Usage
			}
			a.stopReason = m.StopReason
			if m.StopDetails != nil {
				a.details = *m.StopDetails
			}
		}

	case "message_delta":
		if d := ev.Delta; d != nil {
			a.stopReason = d.StopReason
			a.details = stopDetails{}
			if d.StopDetails != nil {
				a.details = *d.StopDetails
			}
		}
		if u := ev.Usage; u != nil {
			a.usage.merge(u)
		}

	case "content_block_start":
		if ev.Index != len(a.blocks) {
			return p, fmt.Errorf("received event of type %s for content block at index %d, expected index %d", name, ev.Index, len(a.blocks))
		}
		b := &accBlock{}
		if s := ev.ContentBlock; s != nil {
			b.typ, b.id, b.name, b.startInput, b.data = s.Type, s.ID, s.Name, s.Input, s.Data
			b.thinking.WriteString(s.Thinking)
			b.signature.WriteString(s.Signature)
		}
		a.blocks = append(a.blocks, b)

	case "content_block_delta":
		b, err := a.block(name, ev.Index)
		if err != nil {
			return p, err
		}
		d := ev.Delta
		if d == nil {
			break
		}
		switch d.Type {
		case "text_delta":
			p.text = d.Text
		case "thinking_delta":
			b.thinking.WriteString(d.Thinking)
			p.thinking = d.Thinking
		case "signature_delta":
			b.signature.WriteString(d.Signature)
		case "input_json_delta":
			b.input.WriteString(d.PartialJSON)
			if b.typ == "tool_use" && b.id != "" {
				p.toolID, p.arguments = b.id, d.PartialJSON
			}
		}

	case "content_block_stop":
		b, err := a.block(name, ev.Index)
		if err != nil {
			return p, err
		}
		b.finalized = true
	}
	return p, nil
}

// block is the block an event addresses.
func (a *accumulator) block(event string, index int) (*accBlock, error) {
	if index < 0 || index >= len(a.blocks) {
		return nil, fmt.Errorf("received event of type %s for content block at index %d but there are only %d content blocks", event, index, len(a.blocks))
	}
	return a.blocks[index], nil
}

// merge folds a later usage into this one. What a later usage leaves out is
// kept, so the opening's input counts survive a closing that reports only the
// output.
func (u *usage) merge(later *usage) {
	if later.InputTokens != nil {
		u.InputTokens = later.InputTokens
	}
	if later.OutputTokens != nil {
		u.OutputTokens = later.OutputTokens
	}
	if later.CacheCreationInputTokens != nil {
		u.CacheCreationInputTokens = later.CacheCreationInputTokens
	}
	if later.CacheReadInputTokens != nil {
		u.CacheReadInputTokens = later.CacheReadInputTokens
	}
	if later.CacheCreation != nil {
		u.CacheCreation = later.CacheCreation
	}
}

// arguments is the call's arguments, and whether the block holds a call at
// all. It does not until the block has reached its own stop: a call the stream
// ended in the middle of is a fragment, and a fragment is worse than nothing —
// it would be executed against arguments the model never finished choosing. A
// block that did reach its stop is a call the model finished, and it is
// delivered with its arguments as written, parseable or not: arguments that do
// not parse are the model's mistake, and the application has to receive the
// call to answer the model that they were invalid. A call that takes no
// arguments sends no pieces, and is complete with an empty object.
func (b *accBlock) arguments() (string, bool) {
	if !b.finalized {
		return "", false
	}
	args := strings.TrimSpace(b.input.String())
	if args == "" {
		if start := strings.TrimSpace(string(b.startInput)); start != "" && llm.WholeArguments(start) {
			return start, true
		}
		return "{}", true
	}
	return args, true
}

// toolCalls reads the calls the model finished writing out of the message.
func (a *accumulator) toolCalls() []llm.ToolCall {
	var calls []llm.ToolCall
	for _, b := range a.blocks {
		if b.typ != "tool_use" {
			continue
		}
		if args, ok := b.arguments(); ok {
			calls = append(calls, llm.ToolCall{ID: b.id, Name: b.name, Arguments: args})
		}
	}
	return calls
}

// reasoning reads the thinking blocks out of the message so they can be
// replayed on the next request. A block whose signature has not arrived is not
// one the API will take back, and sending it unsigned fails the request it was
// kept for.
func (a *accumulator) reasoning() []llm.ReasoningBlock {
	var blocks []llm.ReasoningBlock
	for _, b := range a.blocks {
		switch b.typ {
		case "thinking":
			if sig := b.signature.String(); b.finalized && sig != "" {
				blocks = append(blocks, llm.ReasoningBlock{Text: b.thinking.String(), Signature: sig})
			}
		case "redacted_thinking":
			blocks = append(blocks, llm.ReasoningBlock{Redacted: b.data})
		}
	}
	return blocks
}

// knownEvents are the events this backend acts on. Any other name is passed
// over, so an event the API adds tomorrow does not fail a reply today.
var knownEvents = map[string]bool{
	"message_start":       true,
	"message_delta":       true,
	"message_stop":        true,
	"content_block_start": true,
	"content_block_delta": true,
	"content_block_stop":  true,
	"ping":                true,
	"error":               true,
}

// decodeEvent reads one frame. The event is named by its event line, and by
// the type in its payload where a gateway wrote none. The name comes back
// empty for a frame that is none of the events above, which is for the caller
// to skip. A known event whose payload cannot be read is an error: skipping it
// would lose argument fragments without a word.
func decodeEvent(f sse.Frame) (name string, ev *streamEvent, err error) {
	name = f.Name
	if name == "ping" {
		return name, nil, nil
	}
	if name != "" && !knownEvents[name] {
		return "", nil, nil
	}
	ev = &streamEvent{}
	if err := json.Unmarshal(f.Data, ev); err != nil {
		if name == "" {
			// A frame with no name and no payload to name it by is not one
			// of ours.
			return "", nil, nil
		}
		return "", nil, fmt.Errorf("reading the %s event: %w", name, err)
	}
	if name == "" {
		name = ev.Type
		if !knownEvents[name] {
			return "", nil, nil
		}
	}
	return name, ev, nil
}
