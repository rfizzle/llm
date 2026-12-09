package anthropic

import (
	"strconv"
	"testing"

	"github.com/rfizzle/llm"
)

func argsDelta(index int, partial string) string {
	return "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":" + strconv.Itoa(index) +
		",\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":" + quote(partial) + "}}\n\n"
}

func opening(index int, id string) string {
	return "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":" + strconv.Itoa(index) +
		",\"content_block\":{\"type\":\"tool_use\",\"id\":\"" + id + "\",\"name\":\"read_file\",\"input\":{}}}\n\n"
}

func closing(index int) string {
	return "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":" + strconv.Itoa(index) + "}\n\n"
}

func finalOf(events []llm.StreamEvent) llm.StreamEvent { return events[len(events)-1] }

// A call the stream was cut in the middle of is no call: its arguments are a
// fragment, and the one before it, which the model finished, is kept.
func TestStream_ACutMidCallReturnsNoCallForThatBlock(t *testing.T) {
	events := rawStream(t,
		"event: message_start\ndata: "+framingStart+"\n\n"+
			opening(0, "done")+argsDelta(0, `{"path":"a"}`)+closing(0)+
			opening(1, "cut")+argsDelta(1, `{"path":"b`))
	last := finalOf(events)
	if !last.Done || last.Err != nil {
		t.Fatalf("last %+v", last)
	}
	if len(last.ToolCalls) != 1 || last.ToolCalls[0].ID != "done" {
		t.Errorf("calls = %+v, want only the one the model finished", last.ToolCalls)
	}
}

// A message that stops cleanly does not make a block finished that never
// said so.
func TestStream_AMessageStopDoesNotFinishABlock(t *testing.T) {
	events := rawStream(t,
		"event: message_start\ndata: "+framingStart+"\n\n"+
			opening(0, "open")+argsDelta(0, `{"path":"a"}`)+
			"event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":4}}\n\n"+
			"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n")
	last := finalOf(events)
	if !last.Done || last.Err != nil || len(last.ToolCalls) != 0 {
		t.Errorf("a block that never stopped must not be a call: %+v", last)
	}
}

// A call the model finished is delivered with its arguments as written, even
// where they do not parse: the application answers the model that they were
// invalid, which it cannot do for a call it never received.
func TestStream_AFinishedCallWithArgumentsThatDoNotParseIsDelivered(t *testing.T) {
	events := rawStream(t,
		"event: message_start\ndata: "+framingStart+"\n\n"+
			opening(0, "bad")+argsDelta(0, `{"path":`)+closing(0)+
			"event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":4}}\n\n"+
			"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n")
	last := finalOf(events)
	if last.Err != nil || len(last.ToolCalls) != 1 || last.ToolCalls[0].ID != "bad" || last.ToolCalls[0].Arguments != `{"path":` {
		t.Errorf("last = %+v, want the call as written", last)
	}
	if last.Stop != llm.StopTool {
		t.Errorf("stop = %q", last.Stop)
	}
}

// At the output ceiling the calls are still judged by whether they parse: a
// reply cut there may have stopped inside one.
func TestStream_ACeilingStillDropsACallThatDoesNotParse(t *testing.T) {
	events := rawStream(t,
		"event: message_start\ndata: "+framingStart+"\n\n"+
			opening(0, "done")+argsDelta(0, `{"path":"a"}`)+closing(0)+
			opening(1, "bad")+argsDelta(1, `{"path":`)+closing(1)+
			"event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"max_tokens\"},\"usage\":{\"output_tokens\":4}}\n\n"+
			"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n")
	last := finalOf(events)
	if last.Stop != llm.StopLength || len(last.ToolCalls) != 1 || last.ToolCalls[0].ID != "done" {
		t.Errorf("last = %+v, want only the call that parses", last)
	}
}

// A call that takes no arguments sends none, and is whole with an empty
// object. Dropping it would be the opposite mistake.
func TestStream_ACallWithNoArgumentsIsWhole(t *testing.T) {
	events := rawStream(t,
		"event: message_start\ndata: "+framingStart+"\n\n"+
			opening(0, "bare")+closing(0)+
			opening(1, "empty")+argsDelta(1, "")+closing(1)+
			"event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":4}}\n\n"+
			"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n")
	last := finalOf(events)
	if len(last.ToolCalls) != 2 || last.ToolCalls[0].Arguments != "{}" || last.ToolCalls[1].Arguments != "{}" {
		t.Errorf("calls = %+v, want two with empty arguments", last.ToolCalls)
	}
	if last.Stop != llm.StopTool {
		t.Errorf("stop = %q", last.Stop)
	}
}

// A failure on the stream carries the calls that were finished and none that
// were not.
func TestStream_AFailureCarriesOnlyTheFinishedCalls(t *testing.T) {
	events := rawStream(t,
		"event: message_start\ndata: "+framingStart+"\n\n"+
			opening(0, "done")+argsDelta(0, `{"path":"a"}`)+closing(0)+
			opening(1, "cut")+argsDelta(1, `{"path":"b"}`)+
			"event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"Overloaded\"}}\n\n")
	last := finalOf(events)
	if last.Err == nil || len(last.ToolCalls) != 1 || last.ToolCalls[0].ID != "done" {
		t.Errorf("last = %+v", last)
	}
}

// Thinking that was not closed is not thinking the API will take back, even
// where its signature arrived.
func TestStream_ThinkingThatNeverClosedIsDropped(t *testing.T) {
	events := rawStream(t,
		"event: message_start\ndata: "+framingStart+"\n\n"+
			"event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}}\n\n"+
			"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"weighing\"}}\n\n"+
			"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"signature_delta\",\"signature\":\"sig\"}}\n\n"+
			"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n")
	if last := finalOf(events); len(last.Reasoning) != 0 {
		t.Errorf("reasoning = %+v, want none", last.Reasoning)
	}
}
