package chatwire

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"

	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/cache"
	"github.com/rfizzle/llm/failure"
	"github.com/rfizzle/llm/internal/idle"
	"github.com/rfizzle/llm/internal/sse"
)

// toolCallAccumulator is one call as the stream writes it. The arguments are
// a builder rather than a string because a large one arrives in very small
// pieces — a 300 KB file body comes in fragments of a few dozen bytes, and
// re-allocating the whole of it per fragment costs quadratic time on the
// goroutine that is reading the wire.
type toolCallAccumulator struct {
	id   string
	name string
	args strings.Builder
}

// toolCallSet holds a round's tool calls in the order the stream opened them,
// addressed by the id the rest of the session answers them by.
//
// The `index` field is not that address. A gateway is free to number a round's
// calls from 1, to leave a gap where a call was abandoned, or to omit the
// index from the continuation chunks altogether, and a set keyed by index
// answered all three by folding two calls into one: the model asks for two
// tools, gets a result for one, and the turn runs on owing an answer nobody
// will send. The Responses reader keys its calls by id for the same reason.
// The index survives here only as the address for chunks that carry no id,
// which in this dialect is every fragment after the one that opens a call.
type toolCallSet struct {
	order   []*toolCallAccumulator
	byID    map[string]*toolCallAccumulator
	byIndex map[int]*toolCallAccumulator
}

func newToolCallSet() *toolCallSet {
	return &toolCallSet{
		byID:    map[string]*toolCallAccumulator{},
		byIndex: map[int]*toolCallAccumulator{},
	}
}

// toolCallDelta is one call's fragment in a stream chunk.
type toolCallDelta struct {
	Index    *int   `json:"index"`
	ID       string `json:"id"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

// errUnaddressedToolCall is a chunk carrying neither of the two addresses.
// There is no honest place to put it: read as call 0, which is what this did
// once, it appends one call's arguments to another call's and hands a tool
// input the model never wrote — silently, and invisibly in the transcript. A
// round that ends here keeps the calls that were finished, so the session can
// still offer to continue from them.
var errUnaddressedToolCall = errors.New("tool call chunk carries neither an id nor an index")

// accumulate places one chunk's fragment on the call it belongs to, opening
// the call when this is the chunk that names it.
func (s *toolCallSet) accumulate(tc toolCallDelta) (*toolCallAccumulator, error) {
	acc := s.find(tc)
	if acc == nil {
		if tc.ID == "" && tc.Index == nil {
			return nil, errUnaddressedToolCall
		}
		acc = &toolCallAccumulator{}
		s.order = append(s.order, acc)
	}
	if tc.ID != "" {
		acc.id = tc.ID
		s.byID[tc.ID] = acc
	}
	if tc.Index != nil {
		s.byIndex[*tc.Index] = acc
	}
	if tc.Function.Name != "" {
		acc.name = tc.Function.Name
	}
	acc.args.WriteString(tc.Function.Arguments)
	return acc, nil
}

// find resolves the addresses on a chunk against the calls already open. An
// index addresses only the call it was last seen on: a gateway that reuses a
// number for a second call names that call's id in the same chunk, so the id
// decides and the number follows the new call.
func (s *toolCallSet) find(tc toolCallDelta) *toolCallAccumulator {
	if tc.ID != "" {
		if acc, ok := s.byID[tc.ID]; ok {
			return acc
		}
	}
	if tc.Index == nil {
		return nil
	}
	acc, ok := s.byIndex[*tc.Index]
	if !ok || (tc.ID != "" && acc.id != "" && acc.id != tc.ID) {
		return nil
	}
	return acc
}

// calls assembles the accumulated deltas in the order the calls were opened.
// It is called on a half-filled set too, when a stream breaks or a ceiling
// lands mid-accumulation, so a call that was opened and never named is still
// carried here and judged by whoever asks for whole calls.
func (s *toolCallSet) calls() []llm.ToolCall {
	calls := make([]llm.ToolCall, 0, len(s.order))
	for _, acc := range s.order {
		calls = append(calls, llm.ToolCall{
			ID:        acc.id,
			Name:      acc.name,
			Arguments: acc.args.String(),
		})
	}
	return calls
}

// chunk is one data line of the stream: the parts of it this reader uses.
type chunk struct {
	Choices []struct {
		Delta struct {
			Content   string          `json:"content"`
			ToolCalls []toolCallDelta `json:"tool_calls"`
		} `json:"delta"`
		FinishReason string `json:"finish_reason"`
	} `json:"choices"`
	Usage *chunkUsage `json:"usage"`
	// Error is what a provider writes into a chunk of an open stream when the
	// request fails after the response has begun.
	Error json.RawMessage `json:"error"`
}

// chunkUsage is a chunk's usage, with the pointers that tell a cache field
// sent as zero from one not sent at all: a gateway forwarding to the Messages
// API, LiteLLM among them, reports what it wrote into the cache as
// `cache_creation_input_tokens` at the top of the usage, beside the read
// OpenAI's own shape carries under the prompt's details.
type chunkUsage struct {
	PromptTokens             int  `json:"prompt_tokens"`
	CompletionTokens         int  `json:"completion_tokens"`
	CacheCreationInputTokens *int `json:"cache_creation_input_tokens"`
	PromptTokensDetails      *struct {
		CachedTokens *int `json:"cached_tokens"`
	} `json:"prompt_tokens_details"`
}

// round is one stream's state as its chunks arrive.
type round struct {
	send      func(llm.StreamEvent) bool
	classify  func(error) error
	requestID string
	toolCalls *toolCallSet
	usage     *llm.Usage
	stop      llm.StopReason
	// The reason and the tokens arrive in separate chunks, so the ending is
	// held until both are in hand rather than sent on the first of them.
	// StopEnd is the zero value, so the flag is what says a reason has been
	// read at all.
	stopped bool
	// started is set by the first chunk that carries a choice or the usage.
	// A reply that never had one was no chat-completions stream, whatever its
	// status said.
	started bool
}

// Stream reads the event stream of a response Open returned, and closes its
// body. The stream runs under the watch, which every line read pushes forward.
// key is the one the request was sent under, which a failure quoting the reply
// leaves out.
func Stream(ctx context.Context, resp *http.Response, classify func(error) error, watch *idle.Watch, key string) <-chan llm.StreamEvent {
	ch := make(chan llm.StreamEvent)
	go func() {
		defer close(ch)
		defer resp.Body.Close()
		defer watch.Stop()
		send := idle.NewSender(ctx, ch, watch.Grace()).Send
		r := &round{send: send, classify: classify, requestID: resp.Header.Get("x-request-id"), toolCalls: newToolCallSet()}

		// Every line pushes the idle deadline forward, the blank separators
		// and the comments this loop goes on to ignore included: what it
		// watches for is silence on the wire (internal/idle).
		began := sse.NewHead(key)
		body := sse.NewLineReader(io.TeeReader(resp.Body, began), watch.Alive)
		for {
			frame, ok := body.Next()
			if !ok {
				break
			}
			// A gateway holds a quiet stream open with a comment, and each
			// reaches the caller as an event that carries nothing
			// (StreamEvent.Keepalive).
			if frame.Comment {
				if !send(llm.StreamEvent{Keepalive: true}) {
					return
				}
				continue
			}
			payload := bytes.TrimSpace(frame.Data)
			if len(payload) == 0 {
				continue
			}
			if string(payload) == "[DONE]" {
				break
			}
			var c chunk
			if err := json.Unmarshal(payload, &c); err != nil {
				r.fail(fmt.Errorf("reading a stream chunk: %w", err))
				return
			}
			if r.apply(&c) {
				return
			}
		}

		// A cancelled body can read as a clean end, so the deadline is asked
		// before the round is called finished.
		if err := watch.Err(body.Err()); err != nil {
			r.fail(err)
			return
		}
		// A reply that carried no chunk was not the stream it was asked for,
		// whatever its status said: a gateway's page, a proxy's JSON and an
		// empty body all end the loop above without an error, and reporting
		// any of them as an empty answer would be the model saying nothing.
		if !r.started {
			notStream := sse.NotAStream(resp, began, "chat completions", key)
			notStream.RequestID = resp.Header.Get("x-request-id")
			r.fail(notStream)
			return
		}
		send(r.terminal())
	}()
	return ch
}

// apply reads one chunk, and reports whether the round is over.
func (r *round) apply(c *chunk) (over bool) {
	if e := bytes.TrimSpace(c.Error); len(e) > 0 && string(e) != "null" {
		r.fail(streamError(e, r.requestID))
		return true
	}
	if c.Usage != nil || len(c.Choices) > 0 {
		r.started = true
	}
	if c.Usage != nil {
		r.usage = chatUsage(c.Usage)
		// With stream_options.include_usage the tokens for the whole round
		// come in a chunk of their own, after the chunk that named the finish
		// reason and with no choices in it. A round that ended on the reason
		// alone threw them away, so every round that called a tool went
		// unbilled and uncalibrated.
		if r.stopped {
			r.send(r.terminal())
			return true
		}
	}

	if len(c.Choices) == 0 {
		// A frame with no choices and no usage is a ping: the gateway is
		// writing and has nothing to say.
		if c.Usage == nil {
			return !r.send(llm.StreamEvent{Keepalive: true})
		}
		return false
	}

	choice := c.Choices[0]
	if choice.Delta.Content != "" {
		if !r.send(llm.StreamEvent{Token: choice.Delta.Content}) {
			return true
		}
	}
	for _, tc := range choice.Delta.ToolCalls {
		acc, err := r.toolCalls.accumulate(tc)
		if err != nil {
			r.fail(err)
			return true
		}
		// The arguments as they are written. This dialect puts the id on the
		// first chunk of a call and omits it from the rest, so the fragment
		// is addressed from the accumulator rather than from the chunk. A
		// chunk that somehow arrives before any id does still accumulates
		// into the call and is simply not reported: a fragment addressed to
		// nothing would count toward a call nobody made.
		if acc.id != "" && tc.Function.Arguments != "" {
			if !r.send(llm.StreamEvent{ToolCallDelta: &llm.ToolCallDelta{ID: acc.id, Arguments: tc.Function.Arguments}}) {
				return true
			}
		}
	}

	// The reason is empty on every chunk but the last of a choice. A ceiling
	// reached mid-call is reported here as "length" and never as
	// "tool_calls", so the ending is named by the reason the model sent
	// rather than derived from the calls in hand.
	if choice.FinishReason != "" {
		r.stop = Stop(choice.FinishReason)
		r.stopped = true
	}
	return false
}

// fail ends the stream with a classified failure. The calls the model had
// finished writing travel with it, so the session can offer to continue from
// them rather than only from the top.
func (r *round) fail(err error) {
	r.send(llm.StreamEvent{ToolCalls: llm.CompletedToolCalls(r.toolCalls.calls()), Err: r.classify(err), Done: true})
}

// chatUsage is a chunk's usage in Usage's terms. Without the write a
// gateway's cache writes were billed as fresh input, which understated every
// round on it by the write premium: twice the input rate on the hour's
// lease, and every round of a growing conversation writes something.
func chatUsage(u *chunkUsage) *llm.Usage {
	usage := &llm.Usage{
		PromptTokens:     u.PromptTokens,
		CompletionTokens: u.CompletionTokens,
	}
	if d := u.PromptTokensDetails; d != nil && d.CachedTokens != nil {
		usage.CachedTokens = *d.CachedTokens
		usage.Reports |= cache.FieldCachedTokens
	}
	if w := u.CacheCreationInputTokens; w != nil {
		usage.Reports |= cache.FieldCreation
		usage.CacheCreationTokens = max(*w, 0)
		// Usage promises the write is inside the prompt count. A gateway
		// that counted it beside the prompt instead would otherwise leave
		// less than nothing for the fresh part, and the ledger would price
		// a negative input; it is added, as the Messages API's converter
		// adds it.
		if usage.CachedTokens+usage.CacheCreationTokens > usage.PromptTokens {
			usage.PromptTokens += usage.CacheCreationTokens
		}
	}
	return usage
}

// declined is what a filtered reply says: the sentence every backend uses
// for a reply the model's provider declined, and the reason this dialect
// names.
const declined = "request was declined by the model's safety system (content_filter)"

// terminal is the event that ends the stream, whichever of the two endings got
// here: the usage chunk that follows the finish reason, or the body running out
// under it — which is also the ending of a gateway that sends no usage at all,
// and of one that folds usage into the finish-reason chunk.
//
// What a call is judged by depends on what ended the stream, because this
// dialect has no per-call end marker. A stream that named a finish reason other
// than the ceiling finished its calls: the model stopped writing, so each call
// with an id and a name is delivered with its arguments as written, parseable
// or not. Arguments that do not parse are the model's mistake, and the
// application has to receive the call to answer the model that they were
// invalid. A body that ended with no reason, or at the ceiling, may have been
// cut inside a call, which says nothing about what the call was to be; only
// the calls that are whole are delivered then, since half a JSON object would
// reach a tool as input the model never wrote. The stop reason is the one the
// stream named, so a round that ended as a tool round may carry no calls.
func (r *round) terminal() llm.StreamEvent {
	// A reply the endpoint filtered is a failure that says so, as a declined
	// reply is on every other dialect, and not a finished reply with nothing
	// in it. Words that streamed before the filter have been delivered.
	if r.stop == llm.StopRefusal {
		return llm.StreamEvent{Err: r.classify(&failure.APIError{Message: declined, RequestID: r.requestID, Class: failure.ClassDeclined}), Done: true}
	}
	calls := r.toolCalls.calls()
	if r.stopped && r.stop != llm.StopLength {
		calls = named(calls)
	} else {
		calls = llm.CompletedToolCalls(calls)
	}
	if len(calls) == 0 {
		// An empty non-nil slice on a terminal event is a round with tool
		// calls to every reader that only checks the length.
		calls = nil
	}
	return llm.StreamEvent{ToolCalls: calls, Usage: r.usage, Stop: r.stop, Done: true}
}

// named is the calls that carry an id to answer with and a name to dispatch
// on, whatever their arguments hold.
func named(calls []llm.ToolCall) []llm.ToolCall {
	var out []llm.ToolCall
	for _, tc := range calls {
		if tc.ID != "" && tc.Name != "" {
			out = append(out, tc)
		}
	}
	return out
}

// Stop maps this dialect's finish reason onto the caller's closed set. The
// legacy `function_call` spelling is here because a gateway speaking an older
// revision of this API still sends it, and a round of tools read as a
// finished answer would close the turn owing results.
func Stop(reason string) llm.StopReason {
	switch reason {
	case "stop", "":
		return llm.StopEnd
	case "tool_calls", "function_call":
		return llm.StopTool
	case "length":
		return llm.StopLength
	case "content_filter":
		return llm.StopRefusal
	default:
		return llm.StopOther
	}
}
