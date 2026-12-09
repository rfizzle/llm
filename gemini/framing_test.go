package gemini

import (
	"context"
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/cache"
	"github.com/rfizzle/llm/failure"
	"github.com/rfizzle/llm/internal/llmtest"
	"github.com/rfizzle/llm/internal/testhttp"
)

// rawStream runs one turn against an origin that writes body as it is, and
// returns every event the turn produced.
func rawStream(t *testing.T, body string) []llm.StreamEvent {
	t.Helper()
	srv := llmtest.HTTP.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, body)
	}))
	defer srv.Close()
	events, err := newTestProvider(t, srv.URL).StreamCompletion(context.Background(),
		[]llm.Message{{Role: llm.RoleUser, Content: "hi"}}, llm.CompletionOpts{})
	if err != nil {
		t.Fatal(err)
	}
	var out []llm.StreamEvent
	for ev := range events {
		out = append(out, ev)
	}
	return out
}

func textOf(events []llm.StreamEvent) string {
	var text string
	for _, ev := range events {
		text += ev.Token
	}
	return text
}

func thinkingOf(events []llm.StreamEvent) string {
	var text string
	for _, ev := range events {
		text += ev.Thinking
	}
	return text
}

// The reply is the same however the frames are written: the line endings, the
// optional space after the colon, and one frame or several.
func TestFraming_TheReplyDoesNotDependOnHowTheFramesAreWritten(t *testing.T) {
	one := `{"candidates":[{"content":{"parts":[{"text":"o"}]}}]}`
	two := `{"candidates":[{"content":{"parts":[{"text":"k"}]},"finishReason":"STOP"}]}`
	for _, tc := range []struct{ name, body string }{
		{"blank lines", "data: " + one + "\n\ndata: " + two + "\n\n"},
		{"carriage returns", "data: " + one + "\r\n\r\ndata: " + two + "\r\n\r\n"},
		{"no space after the colon", "data:" + one + "\n\ndata:" + two + "\n\n"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			events := rawStream(t, tc.body)
			last := events[len(events)-1]
			if !last.Done || last.Err != nil {
				t.Fatalf("the turn did not finish: %+v", last)
			}
			if got := textOf(events); got != "ok" {
				t.Errorf("text = %q, want ok", got)
			}
			if last.Stop != llm.StopEnd {
				t.Errorf("stop = %q", last.Stop)
			}
		})
	}
}

// What a client does not know is not a failure: a field it has no name for is
// passed over and the reply around it arrives whole.
func TestFraming_UnknownFieldsAreIgnored(t *testing.T) {
	events := rawStream(t, `data: {"candidates":[{"content":{"role":"model","parts":[{"text":"ok","somethingNew":1}]},"index":0,"safetyRatings":[{"category":"X","probability":"LOW"}],"futureField":{"a":1}}],"modelVersion":"gemini-x","responseId":"r1","futureTop":true}`+"\n\n")
	last := events[len(events)-1]
	if !last.Done || last.Err != nil || textOf(events) != "ok" {
		t.Fatalf("text %q, last %+v", textOf(events), last)
	}
}

// The last chunk may carry the usage and nothing else, and a chunk may carry
// no candidate at all.
func TestFraming_ChunksWithNoCandidates(t *testing.T) {
	events := rawStream(t,
		`data: {"candidates":[{"content":{"parts":[{"text":"hello"}]},"finishReason":"STOP"}]}`+"\n\n"+
			`data: {"usageMetadata":{"promptTokenCount":12,"candidatesTokenCount":3,"totalTokenCount":15}}`+"\n\n"+
			`data: {}`+"\n\n")
	last := events[len(events)-1]
	if !last.Done || last.Err != nil || textOf(events) != "hello" {
		t.Fatalf("text %q, last %+v", textOf(events), last)
	}
	if last.Usage == nil || last.Usage.PromptTokens != 12 || last.Usage.CompletionTokens != 3 || last.Usage.CachedTokens != 0 {
		t.Errorf("usage = %+v", last.Usage)
	}
	if last.Usage.Reports != 0 {
		t.Errorf("a response that names no cached count reports no cache field, got %v", last.Usage.Reports)
	}
	if last.Stop != llm.StopEnd {
		t.Errorf("the finish reason of an earlier chunk is kept, stop = %q", last.Stop)
	}
}

// The cached count is reported when the API names one, and the prompt count
// already contains it.
func TestFraming_CachedTokensAreReported(t *testing.T) {
	events := rawStream(t, `data: {"candidates":[{"content":{"parts":[{"text":"x"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":100,"cachedContentTokenCount":80,"candidatesTokenCount":5}}`+"\n\n")
	u := events[len(events)-1].Usage
	if u == nil || u.PromptTokens != 100 || u.CachedTokens != 80 || u.CompletionTokens != 5 || u.Reports != cache.FieldCachedContent {
		t.Errorf("usage = %+v", u)
	}
}

// A function call arrives whole in one part, after some text and with a
// signature, and leaves as a fragment and then as a call.
func TestFraming_ACallAmongText(t *testing.T) {
	events := rawStream(t,
		`data: {"candidates":[{"content":{"parts":[{"text":"I'll look"}]}}]}`+"\n\n"+
			`data: {"candidates":[{"content":{"parts":[{"functionCall":{"name":"read_file","args":{"path":"a.go","n":9007199254740993}},"thoughtSignature":"+/+/"}]},"finishReason":"STOP"}]}`+"\n\n")
	last := events[len(events)-1]
	if !last.Done || last.Err != nil || textOf(events) != "I'll look" {
		t.Fatalf("text %q, last %+v", textOf(events), last)
	}
	if len(last.ToolCalls) != 1 {
		t.Fatalf("calls = %+v", last.ToolCalls)
	}
	call := last.ToolCalls[0]
	if call.Name != "read_file" || call.ID == "" || call.Signature != "+/+/" {
		t.Errorf("call = %+v", call)
	}
	if last.Stop != llm.StopTool {
		t.Errorf("stop = %q, want tool", last.Stop)
	}
	var fragments []llm.ToolCallDelta
	for _, ev := range events {
		if ev.ToolCallDelta != nil {
			fragments = append(fragments, *ev.ToolCallDelta)
		}
	}
	if len(fragments) != 1 || fragments[0].ID != call.ID || fragments[0].Arguments != call.Arguments {
		t.Errorf("fragments = %+v, call arguments %q", fragments, call.Arguments)
	}
}

// Thinking arrives in chunks and a signature closes the block it belongs to.
func TestFraming_ThoughtChunksJoinUntilSigned(t *testing.T) {
	events := rawStream(t,
		`data: {"candidates":[{"content":{"parts":[{"text":"I should ","thought":true}]}}]}`+"\n\n"+
			`data: {"candidates":[{"content":{"parts":[{"text":"grep it","thought":true,"thoughtSignature":"c2ln"}]}}]}`+"\n\n"+
			`data: {"candidates":[{"content":{"parts":[{"text":"done"}]},"finishReason":"STOP"}]}`+"\n\n")
	last := events[len(events)-1]
	if !last.Done || last.Err != nil {
		t.Fatalf("last %+v", last)
	}
	if got := thinkingOf(events); got != "I should grep it" {
		t.Errorf("thinking = %q", got)
	}
	if got := textOf(events); got != "done" {
		t.Errorf("a thought is not the answer, text = %q", got)
	}
	if len(last.Reasoning) != 1 || last.Reasoning[0].Text != "I should grep it" || last.Reasoning[0].Signature != "c2ln" {
		t.Errorf("reasoning = %+v", last.Reasoning)
	}
}

// A reply the API cut at the ceiling is reported as one.
func TestFraming_TheCeilingIsNamed(t *testing.T) {
	events := rawStream(t, `data: {"candidates":[{"content":{"parts":[{"text":"partial"}]},"finishReason":"MAX_TOKENS"}]}`+"\n\n")
	last := events[len(events)-1]
	if last.Stop != llm.StopLength || textOf(events) != "partial" {
		t.Errorf("stop %q, text %q", last.Stop, textOf(events))
	}
}

// Each data line is a chunk as soon as its newline is read: a final line the
// body ended after needs no blank line to follow it, and the finish reason and
// usage it carries are not lost.
func TestFraming_AFinalDataLineNeedsNoBlankLine(t *testing.T) {
	events := rawStream(t, `data: {"candidates":[{"content":{"parts":[{"text":"a"}]}}]}`+"\n\n"+
		`data: {"candidates":[{"content":{"parts":[{"functionCall":{"name":"read_file","args":{"path":"a"}}}]},"finishReason":"STOP"}]}`+"\n")
	last := events[len(events)-1]
	if !last.Done || last.Err != nil {
		t.Fatalf("last %+v", last)
	}
	if len(last.ToolCalls) != 1 || last.ToolCalls[0].Name != "read_file" {
		t.Errorf("calls = %+v, want the call on the final line", last.ToolCalls)
	}
	if textOf(events) != "a" {
		t.Errorf("text = %q", textOf(events))
	}
}

// A fragment the body ended in the middle of, cut before its newline, is not
// delivered: a call read from half a line is a call that may be half written.
// What arrived whole before it is kept.
func TestFraming_AFragmentCutBeforeItsNewlineIsDropped(t *testing.T) {
	events := rawStream(t, `data: {"candidates":[{"content":{"parts":[{"text":"a"}]}}]}`+"\n\n"+
		`data: {"candidates":[{"content":{"parts":[{"functionCall":{"name":"read_file","args":{"path":"a"}}}]},"finishReason":"STOP"}]}`)
	last := events[len(events)-1]
	if !last.Done || last.Err != nil {
		t.Fatalf("last %+v", last)
	}
	if len(last.ToolCalls) != 0 {
		t.Errorf("calls = %+v, want none from a line that was never finished", last.ToolCalls)
	}
	if textOf(events) != "a" {
		t.Errorf("text = %q", textOf(events))
	}
}

// Arguments are carried as the model wrote them: a number past what a float
// holds keeps its digits, and a call with no arguments, or a null, has an
// empty object, which is what a reader of them is owed.
func TestFraming_ArgumentsAreKeptAsWritten(t *testing.T) {
	events := rawStream(t, `data: {"candidates":[{"content":{"parts":[`+
		`{"functionCall":{"name":"a","args":{"n":9007199254740993,"s":"x"}}},`+
		`{"functionCall":{"name":"b"}},`+
		`{"functionCall":{"name":"c","args":null}}`+
		`]},"finishReason":"STOP"}]}`+"\n\n")
	last := events[len(events)-1]
	if len(last.ToolCalls) != 3 {
		t.Fatalf("calls = %+v", last.ToolCalls)
	}
	want := []string{`{"n":9007199254740993,"s":"x"}`, `{}`, `{}`}
	for i, call := range last.ToolCalls {
		if call.Arguments != want[i] {
			t.Errorf("call %d arguments = %q, want %q", i, call.Arguments, want[i])
		}
	}
}

// A signature comes back out of the reply as the text it arrived as, whether it
// was on a thought or on a call, so that the next request can put it where it
// belongs.
func TestFraming_SignaturesComeBackAsTheyArrived(t *testing.T) {
	events := rawStream(t, `data: {"candidates":[{"content":{"parts":[`+
		`{"text":"plan","thought":true,"thoughtSignature":"++//aGk="},`+
		`{"functionCall":{"name":"a","args":{}},"thoughtSignature":"/+8="}`+
		`]},"finishReason":"STOP"}]}`+"\n\n")
	last := events[len(events)-1]
	if len(last.Reasoning) != 1 || last.Reasoning[0].Signature != "++//aGk=" {
		t.Errorf("reasoning = %+v", last.Reasoning)
	}
	if len(last.ToolCalls) != 1 || last.ToolCalls[0].Signature != "/+8=" {
		t.Errorf("calls = %+v", last.ToolCalls)
	}
}

// A comment is a gateway holding a quiet stream open, and reaches the caller
// as an event that carries nothing.
func TestFraming_ACommentIsAKeepalive(t *testing.T) {
	events := rawStream(t, ": hold\n\n"+`data: {"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}]}`+"\n\n")
	var alive int
	for _, ev := range events {
		if ev.Keepalive {
			alive++
		}
	}
	last := events[len(events)-1]
	if alive != 1 || textOf(events) != "ok" || last.Err != nil {
		t.Errorf("keepalives %d, text %q, last %+v", alive, textOf(events), last)
	}
}

// A chunk that is not JSON ends the turn as a reply that was not the shape
// promised, and the calls finished before it travel with the failure.
func TestFraming_AChunkThatIsNotJSONEndsTheTurn(t *testing.T) {
	events := rawStream(t,
		`data: {"candidates":[{"content":{"parts":[{"functionCall":{"id":"c1","name":"read_file","args":{"path":"a"}}}]}}]}`+"\n\n"+
			"data: {not json\n\n")
	last := events[len(events)-1]
	if !last.Done || last.Err == nil {
		t.Fatalf("the turn should end in a failure: %+v", last)
	}
	f, ok := failure.As(last.Err)
	if !ok || f.Class != failure.ClassMalformed {
		t.Fatalf("failure = %v, want the malformed class", last.Err)
	}
	if len(last.ToolCalls) != 1 || last.ToolCalls[0].ID != "c1" {
		t.Errorf("the finished call should ride the failure, got %+v", last.ToolCalls)
	}
}

// A body that breaks is a failed turn and not a short answer.
func TestFraming_ABrokenBodyFailsTheTurn(t *testing.T) {
	srv := llmtest.HTTP.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, `data: {"candidates":[{"content":{"parts":[{"text":"half"}]}}]}`+"\n\n")
		testhttp.Abort(w)
	}))
	defer srv.Close()
	events, err := newTestProvider(t, srv.URL).StreamCompletion(context.Background(),
		[]llm.Message{{Role: llm.RoleUser, Content: "hi"}}, llm.CompletionOpts{})
	if err != nil {
		t.Fatal(err)
	}
	text, _, _, streamErr := llmtest.Drain(t, events)
	if text != "half" || streamErr == nil {
		t.Errorf("text %q, err %v: a body that ended short of its length is a failure", text, streamErr)
	}
}

// A prompt the API refuses to answer comes back with the reason it was blocked
// and no candidate at all. That is a failure naming the reason, and not an
// empty answer.
func TestFraming_ABlockedPromptIsAFailure(t *testing.T) {
	events := rawStream(t, `data: {"promptFeedback":{"blockReason":"PROHIBITED_CONTENT","safetyRatings":[{"category":"X","probability":"HIGH"}]},"usageMetadata":{"promptTokenCount":9,"totalTokenCount":9}}`+"\n\n")
	last := events[len(events)-1]
	if !last.Done || last.Err == nil {
		t.Fatalf("a declined prompt is a failure: %+v", last)
	}
	if msg := last.Err.Error(); !strings.Contains(msg, "declined by the model's safety system") || !strings.Contains(msg, "PROHIBITED_CONTENT") {
		t.Errorf("the failure names what happened and why: %q", msg)
	}
	if !errors.Is(last.Err, failure.ErrDeclined) {
		t.Errorf("the failure is the declined class: %v", last.Err)
	}
}

// A reply the API cut for safety fails the turn with the reason, after the
// words that had already streamed.
func TestFraming_ABlockedEndingIsAFailure(t *testing.T) {
	events := rawStream(t, `data: {"candidates":[{"content":{"parts":[{"text":"half"}]}}]}`+"\n\n"+
		`data: {"candidates":[{"finishReason":"SAFETY"}]}`+"\n\n")
	if events[0].Token != "half" {
		t.Errorf("the words before the block still stream: %+v", events[0])
	}
	last := events[len(events)-1]
	if !last.Done || last.Err == nil || !strings.Contains(last.Err.Error(), "(SAFETY)") {
		t.Fatalf("a blocked ending is a failure naming the reason: %+v", last)
	}
}

// A feedback block that names no reason is no block, and one beside an answer
// does not take the answer's ending away from it.
func TestFraming_PromptFeedbackThatBlocksNothing(t *testing.T) {
	events := rawStream(t, `data: {"promptFeedback":{"blockReason":"BLOCK_REASON_UNSPECIFIED"},"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}]}`+"\n\n")
	last := events[len(events)-1]
	if last.Stop != llm.StopEnd || textOf(events) != "ok" {
		t.Errorf("stop %q, text %q", last.Stop, textOf(events))
	}
	events = rawStream(t, `data: {"promptFeedback":{}}`+"\n\n")
	if last := events[len(events)-1]; last.Err != nil || last.Stop != llm.StopEnd {
		t.Errorf("last %+v", last)
	}
	events = rawStream(t, `data: {"promptFeedback":{"blockReason":"SAFETY"},"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}]}`+"\n\n")
	if last := events[len(events)-1]; last.Stop != llm.StopEnd || textOf(events) != "ok" {
		t.Errorf("an answer outranks the feedback: stop %q, text %q", last.Stop, textOf(events))
	}
}

// The model's thinking is billed as output and counted apart from what it
// wrote, so the completion is both. The fixture's counts add up the way the
// API's own total does.
func TestFraming_ThinkingTokensAreOutput(t *testing.T) {
	events := rawStream(t, `data: {"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":20,"candidatesTokenCount":5,"thoughtsTokenCount":30,"totalTokenCount":55}}`+"\n\n")
	u := events[len(events)-1].Usage
	if u == nil || u.PromptTokens != 20 || u.CompletionTokens != 35 {
		t.Fatalf("usage = %+v, want 20 in and 35 out", u)
	}
	if u.PromptTokens+u.CompletionTokens != 55 {
		t.Errorf("the counts do not add up to the API's total of 55: %+v", u)
	}
	if u.CachedTokens != 0 || u.Reports != 0 {
		t.Errorf("thinking is not a cache field: %+v", u)
	}
}

// The cache's report is the same whether or not the model thought.
func TestFraming_ThinkingTokensLeaveTheCacheReportAlone(t *testing.T) {
	events := rawStream(t, `data: {"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":100,"cachedContentTokenCount":80,"candidatesTokenCount":5,"thoughtsTokenCount":7}}`+"\n\n")
	u := events[len(events)-1].Usage
	if u == nil || u.CompletionTokens != 12 || u.CachedTokens != 80 || u.Reports != cache.FieldCachedContent {
		t.Errorf("usage = %+v", u)
	}
}
