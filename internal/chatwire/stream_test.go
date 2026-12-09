package chatwire

import (
	"context"
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/cache"
	"github.com/rfizzle/llm/failure"
	"github.com/rfizzle/llm/internal/idle"
	"github.com/rfizzle/llm/internal/llmtest"
)

func readStream(t *testing.T, body string) []llm.StreamEvent {
	t.Helper()
	return readStreamFrom(t, io.NopCloser(strings.NewReader(body)))
}

func readStreamFrom(t *testing.T, body io.ReadCloser) []llm.StreamEvent {
	t.Helper()
	ctx, watch := idle.Deadline{}.Guard(context.Background())
	resp := &http.Response{StatusCode: 200, Header: http.Header{"Content-Type": {"text/event-stream"}}, Body: body}
	var out []llm.StreamEvent
	for ev := range Stream(ctx, resp, failure.NewClassifier("test", "KEY", "k"), watch, "k") {
		out = append(out, ev)
	}
	return out
}

func data(chunks ...string) string {
	var b strings.Builder
	for _, c := range chunks {
		b.WriteString("data: " + c + "\n\n")
	}
	return b.String()
}

func text(events []llm.StreamEvent) string {
	var s string
	for _, ev := range events {
		s += ev.Token
	}
	return s
}

const (
	hi       = `{"choices":[{"index":0,"delta":{"content":"hi"}}]}`
	callOpen = `{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"read_file","arguments":""}}]}}]}`
	callArgs = `{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"path\":\"a\"}"}}]},"finish_reason":"tool_calls"}]}`
)

func TestStream_AToolRoundArrivesWhole(t *testing.T) {
	events := readStream(t, data(callOpen, callArgs, `{"choices":[],"usage":{"prompt_tokens":9,"completion_tokens":3}}`, "[DONE]"))
	last := events[len(events)-1]
	if !last.Done || last.Err != nil || last.Stop != llm.StopTool {
		t.Fatalf("last %+v", last)
	}
	if len(last.ToolCalls) != 1 || last.ToolCalls[0].ID != "c1" || last.ToolCalls[0].Arguments != `{"path":"a"}` {
		t.Errorf("calls = %+v", last.ToolCalls)
	}
	if last.Usage == nil || last.Usage.PromptTokens != 9 {
		t.Errorf("the usage chunk after the reason was lost: %+v", last.Usage)
	}
	var fragments int
	for _, ev := range events {
		if ev.ToolCallDelta != nil {
			fragments++
		}
	}
	if fragments != 1 {
		t.Errorf("fragments = %d, want the one with arguments", fragments)
	}
}

// A reply the endpoint filtered fails the turn and says why, after the words
// that had already streamed.
func TestStream_AFilteredReplyIsAFailure(t *testing.T) {
	events := readStream(t, data(hi, `{"choices":[{"index":0,"delta":{},"finish_reason":"content_filter"}]}`, "[DONE]"))
	if text(events) != "hi" {
		t.Errorf("the words before the filter still stream: %q", text(events))
	}
	last := events[len(events)-1]
	if !last.Done || last.Err == nil || !strings.Contains(last.Err.Error(), "declined by the model's safety system (content_filter)") {
		t.Fatalf("a filtered reply is a failure naming the reason: %+v", last)
	}
	if !errors.Is(last.Err, failure.ErrDeclined) {
		t.Errorf("the failure is the declined class: %v", last.Err)
	}
}

// Each data line is read as it arrives: a gateway that writes no blank line
// between chunks, or ends the body on a line with its newline and nothing
// after it, loses nothing. What the body was cut in the middle of is dropped.
func TestStream_ADataLineNeedsNoBlankLineAndAFragmentIsDropped(t *testing.T) {
	events := readStream(t, "data: "+hi+"\ndata: "+strings.Replace(hi, `"hi"`, `" there"`, 1)+"\n")
	if text(events) != "hi there" {
		t.Errorf("text = %q", text(events))
	}

	events = readStream(t, data(hi)+"data: "+callOpen)
	if last := events[len(events)-1]; len(last.ToolCalls) != 0 || text(events) != "hi" {
		t.Errorf("a line cut before its newline was read: text %q, last %+v", text(events), last)
	}
}

func TestStream_AnEmptyDataLineIsNotAnEvent(t *testing.T) {
	events := readStream(t, "data:\n\ndata: \n\n"+data(hi, "[DONE]"))
	if last := events[len(events)-1]; text(events) != "hi" || last.Err != nil || !last.Done {
		t.Errorf("text %q, last %+v", text(events), last)
	}
}

// A comment is a gateway saying it is still there, and reaches the caller as
// an event that carries nothing.
func TestStream_ACommentIsAKeepalive(t *testing.T) {
	events := readStream(t, ": PROCESSING\n\n"+data(hi, "[DONE]"))
	if len(events) < 1 || !events[0].Keepalive || events[0].Token != "" || events[0].Done {
		t.Fatalf("events %+v", events)
	}
	if text(events) != "hi" {
		t.Errorf("text = %q", text(events))
	}
}

// A chunk with nothing in it is a ping, whatever it was.
func TestStream_AChunkWithNoChoicesAndNoUsageIsAKeepalive(t *testing.T) {
	events := readStream(t, data(`{"id":"x"}`, hi, "[DONE]"))
	if !events[0].Keepalive || text(events) != "hi" {
		t.Errorf("events %+v", events)
	}
}

func TestStream_ALineOverTheCapEndsTheTurnWithAFailure(t *testing.T) {
	events := readStream(t, data(hi)+"data: "+strings.Repeat("x", 33<<20)+"\n")
	last := events[len(events)-1]
	if !last.Done || last.Err == nil {
		t.Fatalf("last %+v", last)
	}
	if _, ok := failure.As(last.Err); !ok {
		t.Errorf("the failure is not classified: %v", last.Err)
	}
	if text(events) != "hi" {
		t.Errorf("text = %q", text(events))
	}
}

func TestStream_AChunkThatIsNotJSONEndsTheTurnWithTheCallsThatWereWhole(t *testing.T) {
	events := readStream(t, data(callOpen, `{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{}"}}]}}]}`, "<html>")+"data: [DONE]\n\n")
	last := events[len(events)-1]
	if last.Err == nil || !last.Done {
		t.Fatalf("last %+v", last)
	}
	if len(last.ToolCalls) != 1 {
		t.Errorf("the whole call should travel with the failure: %+v", last.ToolCalls)
	}
}

func TestStream_AFragmentAddressedToNothingFails(t *testing.T) {
	events := readStream(t, data(`{"choices":[{"delta":{"tool_calls":[{"function":{"arguments":"{}"}}]}}]}`))
	if last := events[len(events)-1]; last.Err == nil {
		t.Fatalf("last %+v", last)
	}
}

func TestStream_ACeilingKeepsTheTextAndDropsTheUnfinishedCall(t *testing.T) {
	events := readStream(t, data(hi, callOpen, `{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"pa"}}]},"finish_reason":"length"}]}`, "[DONE]"))
	last := events[len(events)-1]
	if last.Stop != llm.StopLength || len(last.ToolCalls) != 0 || text(events) != "hi" {
		t.Errorf("text %q, last %+v", text(events), last)
	}
}

func TestChatUsage(t *testing.T) {
	events := readStream(t, data(
		`{"choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}`,
		`{"choices":[],"usage":{"prompt_tokens":2400,"completion_tokens":9,"prompt_tokens_details":{"cached_tokens":1800},"cache_creation_input_tokens":500}}`))
	got := events[len(events)-1].Usage
	want := llm.Usage{PromptTokens: 2400, CompletionTokens: 9, CachedTokens: 1800, CacheCreationTokens: 500, Reports: cache.FieldCachedTokens | cache.FieldCreation}
	if got == nil || *got != want {
		t.Errorf("usage = %+v, want %+v", got, want)
	}

	events = readStream(t, data(`{"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":2}}`))
	got = events[len(events)-1].Usage
	if got == nil || got.Reports != 0 || got.CachedTokens != 0 {
		t.Errorf("a usage that names no cache field reported one: %+v", got)
	}

	// A write counted beside the prompt rather than inside it is added.
	events = readStream(t, data(`{"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":50},"cache_creation_input_tokens":80}}`))
	if got := events[len(events)-1].Usage; got == nil || got.PromptTokens != 180 {
		t.Errorf("usage = %+v, want the write added to the prompt", got)
	}
}

func TestStop_MapsEveryReasonTheDialectNames(t *testing.T) {
	for reason, want := range map[string]llm.StopReason{
		"stop": llm.StopEnd, "": llm.StopEnd, "tool_calls": llm.StopTool, "function_call": llm.StopTool,
		"length": llm.StopLength, "content_filter": llm.StopRefusal, "error": llm.StopOther,
		// A reason this dialect has not invented yet.
		"eos": llm.StopOther,
	} {
		if got := Stop(reason); got != want {
			t.Errorf("Stop(%q) = %q, want %q", reason, got, want)
		}
	}
}

// Comments alone keep a stream from going idle: the deadline watches for
// silence on the wire, not for events a caller can read.
func TestStream_CommentsKeepTheIdleDeadlineAlive(t *testing.T) {
	pr, pw := io.Pipe()
	go func() {
		for range 10 {
			_, _ = io.WriteString(pw, ": still here\n")
			time.Sleep(llmtest.Beat)
		}
		_, _ = io.WriteString(pw, data(hi, "[DONE]"))
		_ = pw.Close()
	}()
	ctx, watch := idle.After(llmtest.Idle).Guard(context.Background())
	resp := &http.Response{StatusCode: 200, Body: pr}
	var events []llm.StreamEvent
	for ev := range Stream(ctx, resp, failure.NewClassifier("test", "KEY", "k"), watch, "k") {
		events = append(events, ev)
	}
	if last := events[len(events)-1]; last.Err != nil || text(events) != "hi" {
		t.Errorf("text %q, last %+v", text(events), last)
	}
	if errors.Is(events[len(events)-1].Err, llm.ErrStreamIdle) {
		t.Error("a stream that kept writing went idle")
	}
}

func TestStream_AFinishedCallWithArgumentsThatDoNotParseIsDelivered(t *testing.T) {
	events := readStream(t, data(callOpen, `{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"pa"}}]},"finish_reason":"tool_calls"}]}`, "[DONE]"))
	last := events[len(events)-1]
	if last.Err != nil || !last.Done || last.Stop != llm.StopTool {
		t.Fatalf("last %+v", last)
	}
	if len(last.ToolCalls) != 1 || last.ToolCalls[0].ID != "c1" || last.ToolCalls[0].Arguments != `{"pa` {
		t.Errorf("calls = %+v, want the call as written", last.ToolCalls)
	}
}

func TestStream_AFinishedCallWithNoNameIsNotDelivered(t *testing.T) {
	events := readStream(t, data(`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"arguments":"{"}}]},"finish_reason":"tool_calls"}]}`, "[DONE]"))
	if last := events[len(events)-1]; len(last.ToolCalls) != 0 {
		t.Errorf("calls = %+v", last.ToolCalls)
	}
}

func TestStream_ABodyThatEndedWithNoFinishReasonDropsACallThatDoesNotParse(t *testing.T) {
	events := readStream(t, data(callOpen, `{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"pa"}}]}}]}`, "[DONE]"))
	if last := events[len(events)-1]; last.Err != nil || len(last.ToolCalls) != 0 {
		t.Errorf("last %+v", last)
	}
}

// A consumer that stops reading does not hold the stream's body open.
func TestStream_ReleasesAnAbandonedStream(t *testing.T) {
	first := data(`{"choices":[{"index":0,"delta":{"content":"hi"}}]}`)
	llmtest.PinAbandonedStream(t, func(ctx context.Context, baseURL string, d idle.Deadline) (<-chan llm.StreamEvent, error) {
		ctx, watch := d.Guard(ctx)
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, baseURL, nil)
		if err != nil {
			watch.Stop()
			return nil, err
		}
		resp, err := llmtest.HTTP.Client().Do(req)
		if err != nil {
			watch.Stop()
			return nil, err
		}
		return Stream(ctx, resp, failure.NewClassifier("test", "KEY", "k"), watch, "k"), nil
	}, first, ": still here\n")
}
