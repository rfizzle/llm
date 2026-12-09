package responses

import (
	"context"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/failure"
	"github.com/rfizzle/llm/internal/idle"
)

func readFrames(body string) []llm.StreamEvent {
	classify := failure.NewClassifier("openai", "OPENAI_API_KEY", "sk-xxxx1234")
	var out []llm.StreamEvent
	for ev := range streamResponses(context.Background(), &http.Response{StatusCode: 200, Header: http.Header{"Content-Type": {"text/event-stream"}}, Body: io.NopCloser(strings.NewReader(body))}, classify, &idle.Watch{}, nil, "sk-xxxx1234") {
		out = append(out, ev)
	}
	return out
}

const completedLine = `data: {"type":"response.completed","response":{"status":"completed","output":[],"usage":{"input_tokens":3,"output_tokens":2}}}`

// Each data line is an event of its own: a stream that never writes the blank
// line between events, or after the last one, still delivers them all.
func TestFraming_ADataLineNeedsNoBlankLineAfterIt(t *testing.T) {
	events := readFrames(`data: {"type":"response.output_text.delta","delta":"hi"}` + "\n" + completedLine + "\n")
	last := events[len(events)-1]
	if len(events) != 2 || events[0].Token != "hi" || !last.Done || last.Err != nil || last.Usage == nil || last.Usage.PromptTokens != 3 {
		t.Errorf("events %+v", events)
	}
}

// A last fragment the body ended in the middle of is not an event.
func TestFraming_AFragmentCutBeforeItsNewlineIsDropped(t *testing.T) {
	events := readFrames(`data: {"type":"response.output_text.delta","delta":"hi"}` + "\n\n" + completedLine)
	last := events[len(events)-1]
	if len(events) != 2 || events[0].Token != "hi" || !last.Done || last.Usage != nil {
		t.Errorf("events %+v", events)
	}
}

// An event line names the event for a payload that does not name itself.
func TestFraming_TheEventLineNamesAPayloadThatHasNoType(t *testing.T) {
	events := readFrames("event: response.output_text.delta\n" + `data: {"delta":"hi"}` + "\n\n" +
		"event: response.completed\n" + `data: {"response":{"status":"completed"}}` + "\n\n")
	if len(events) != 2 || events[0].Token != "hi" || !events[1].Done {
		t.Errorf("events %+v", events)
	}
}

// A payload's own type outranks the event line, and a blank line forgets the
// name it saw.
func TestFraming_APayloadTypeOutranksTheEventLine(t *testing.T) {
	events := readFrames("event: response.failed\n" + `data: {"type":"response.output_text.delta","delta":"hi"}` + "\n\n" +
		"event: response.output_text.delta\n\n" + `data: {"delta":"lost"}` + "\n\n" + completedLine + "\n\n")
	if text := events[0].Token; text != "hi" || len(events) != 2 || !events[1].Done || events[1].Err != nil {
		t.Errorf("events %+v", events)
	}
}

func TestFraming_CommentsAreKeepalivesAndEmptyOrDoneLinesAreNot(t *testing.T) {
	events := readFrames(": ping\n\ndata:\n\ndata: [DONE]\n\n" + completedLine + "\n\n")
	if len(events) != 2 || !events[0].Keepalive || !events[1].Done {
		t.Errorf("events %+v", events)
	}
}

func TestFraming_ALineOverTheCapEndsTheTurnWithAFailure(t *testing.T) {
	events := readFrames("data: " + strings.Repeat("x", 33<<20) + "\n\n")
	last := events[len(events)-1]
	if !last.Done || last.Err == nil {
		t.Fatalf("last %+v", last)
	}
	if _, ok := failure.As(last.Err); !ok {
		t.Errorf("not classified: %v", last.Err)
	}
}

// A frame that begins as an object and does not decode ends the turn as a
// reply that was not the shape promised, with the calls finished before it.
func TestFraming_AnEventThatIsNotJSONEndsTheTurn(t *testing.T) {
	events := readFrames(`data: {"type":"response.output_item.done","item":{"type":"function_call","call_id":"c1","name":"read_file","arguments":"{}"}}` + "\n\n" +
		"data: {not json\n\n" + completedLine + "\n\n")
	last := events[len(events)-1]
	if !last.Done || last.Err == nil {
		t.Fatalf("the turn should end in a failure: %+v", last)
	}
	if f, ok := failure.As(last.Err); !ok || f.Class != failure.ClassMalformed {
		t.Fatalf("failure = %v, want the malformed class", last.Err)
	}
	if len(last.ToolCalls) != 1 || last.ToolCalls[0].ID != "c1" {
		t.Errorf("the finished call should ride the failure, got %+v", last.ToolCalls)
	}
}

// Anything that does not begin as an object is noise and is skipped.
func TestFraming_APayloadThatIsNoObjectIsSkipped(t *testing.T) {
	events := readFrames("data: ping\n\ndata: 42\n\ndata: [DONE]\n\n" + completedLine + "\n\n")
	if len(events) != 1 || !events[0].Done || events[0].Err != nil {
		t.Errorf("events %+v", events)
	}
}
