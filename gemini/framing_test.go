package gemini

import (
	"context"
	"io"
	"net/http"
	"testing"

	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/cache"
	"github.com/rfizzle/llm/internal/llmtest"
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

// An event the body ended in the middle of, with no closing blank line, is
// delivered: the vendor's reader hands over the last token at the end of the
// body.
func TestFraming_ATailWithNoClosingBlankLine(t *testing.T) {
	events := rawStream(t, `data: {"candidates":[{"content":{"parts":[{"text":"a"}]}}]}`+"\n\n"+
		`data: {"candidates":[{"content":{"parts":[{"functionCall":{"name":"read_file","args":{"path":"a"}}}]},"finishReason":"STOP"}]}`)
	last := events[len(events)-1]
	if !last.Done || last.Err != nil {
		t.Fatalf("last %+v", last)
	}
	if len(last.ToolCalls) != 1 {
		t.Errorf("calls = %+v, want the call in the tail", last.ToolCalls)
	}
}
