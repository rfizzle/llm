package anthropic

import (
	"context"
	"fmt"
	"net/http"
	"testing"

	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/failure"
	"github.com/rfizzle/llm/internal/llmtest"
)

const framingStart = `{"type":"message_start","message":{"id":"m","type":"message","role":"assistant","content":[],"model":"claude-opus-5","usage":{"input_tokens":3,"output_tokens":1}}}`

// rawStream runs one turn against an origin that writes body as it is, and
// returns every event the turn produced.
func rawStream(t *testing.T, body string) []llm.StreamEvent {
	t.Helper()
	srv := llmtest.HTTP.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, body)
	}))
	defer srv.Close()
	p := newTestAnthropic(llm.ResolveOpts{APIKey: "sk-test", BaseURL: srv.URL})
	ch, err := p.StreamCompletion(context.Background(), []llm.Message{{Role: llm.RoleUser, Content: "hi"}}, llm.CompletionOpts{})
	if err != nil {
		t.Fatal(err)
	}
	var out []llm.StreamEvent
	for ev := range ch {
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

// Line endings, a data field split across lines and a space the framing says
// is optional are the stream's own business: the reply is the same.
func TestFraming_TheReplyDoesNotDependOnHowTheFramesAreWritten(t *testing.T) {
	for _, tc := range []struct{ name, body string }{
		{"carriage returns", "event: message_start\r\ndata: " + framingStart + "\r\n\r\n" +
			"event: content_block_start\r\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\r\n\r\n" +
			"event: content_block_delta\r\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"ok\"}}\r\n\r\n" +
			"event: message_stop\r\ndata: {\"type\":\"message_stop\"}\r\n\r\n"},
		{"a data field on two lines", "event: message_start\ndata: " + framingStart + "\n\n" +
			"event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\ndata: \"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n" +
			"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\ndata: \"delta\":{\"type\":\"text_delta\",\"text\":\"ok\"}}\n\n" +
			"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"},
		{"no space after the colon", "event:message_start\ndata:" + framingStart + "\n\n" +
			"event:content_block_start\ndata:{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n" +
			"event:content_block_delta\ndata:{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"ok\"}}\n\n" +
			"event:message_stop\ndata:{\"type\":\"message_stop\"}\n\n"},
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
		})
	}
}

// What a client does not know is not a failure: an event it has no name for
// and a delta it has no type for are passed over, and the reply around them
// arrives whole.
func TestFraming_UnknownNamesAndDeltasAreIgnored(t *testing.T) {
	events := rawStream(t,
		"event: message_start\ndata: "+framingStart+"\n\n"+
			"event: something_new\ndata: {\"type\":\"something_new\",\"x\":1}\n\n"+
			"event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n"+
			"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"future_delta\",\"x\":\"y\"}}\n\n"+
			"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"ok\"}}\n\n"+
			"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n")
	last := events[len(events)-1]
	if !last.Done || last.Err != nil || textOf(events) != "ok" {
		t.Fatalf("text %q, last %+v", textOf(events), last)
	}
}

// An error the stream reports after it began fails the turn as a classified
// failure, and the calls the model had finished writing travel with it.
func TestFraming_AnErrorEventEndsTheTurnWithTheFinishedCalls(t *testing.T) {
	events := rawStream(t,
		"event: message_start\ndata: "+framingStart+"\n\n"+
			"event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"t1\",\"name\":\"read_file\",\"input\":{}}}\n\n"+
			"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"path\\\":\\\"a\\\"}\"}}\n\n"+
			"event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n"+
			"event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"Overloaded\"}}\n\n")
	last := events[len(events)-1]
	if !last.Done || last.Err == nil {
		t.Fatalf("the turn should end in a failure: %+v", last)
	}
	f, ok := failure.As(last.Err)
	if !ok || f.Class != failure.ClassOverloaded {
		t.Fatalf("failure = %v, want overloaded", last.Err)
	}
	if len(last.ToolCalls) != 1 || last.ToolCalls[0].ID != "t1" || last.ToolCalls[0].Arguments != `{"path":"a"}` {
		t.Errorf("the finished call should ride the failure, got %+v", last.ToolCalls)
	}
}

// A block that starts out of order is a stream that cannot be trusted, and
// ends the turn as a failure.
func TestFraming_ABlockOutOfOrderEndsTheTurn(t *testing.T) {
	events := rawStream(t,
		"event: message_start\ndata: "+framingStart+"\n\n"+
			"event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":3,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n")
	last := events[len(events)-1]
	if !last.Done || last.Err == nil {
		t.Fatalf("an out-of-order block should fail the turn: %+v", last)
	}
}
