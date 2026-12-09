package anthropic

import (
	"testing"

	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/failure"
)

// A gateway that writes no event lines still names each event in its payload.
func TestStream_DataOnlyFramesAreNamedByTheirType(t *testing.T) {
	events := rawStream(t,
		"data: "+framingStart+"\n\n"+
			"data: {\"type\":\"ping\"}\n\n"+
			"data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n"+
			"data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"ok\"}}\n\n"+
			"data: {\"type\":\"message_stop\"}\n\n")
	last := events[len(events)-1]
	if !last.Done || last.Err != nil || textOf(events) != "ok" {
		t.Fatalf("text %q, last %+v", textOf(events), last)
	}
	var pings int
	for _, ev := range events {
		if ev.Keepalive {
			pings++
		}
	}
	if pings != 1 {
		t.Errorf("keepalives = %d, want the ping's one", pings)
	}
}

// A frame with neither a name nor a payload this backend can read is somebody
// else's, and is passed over.
func TestStream_AFrameNoOneNamedIsPassedOver(t *testing.T) {
	events := rawStream(t,
		"event: message_start\ndata: "+framingStart+"\n\n"+
			"data: [DONE]\n\n"+
			"data: {\"type\":\"something_new\"}\n\n"+
			"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n")
	last := events[len(events)-1]
	if !last.Done || last.Err != nil {
		t.Fatalf("last %+v", last)
	}
}

// An event this backend acts on, whose payload it cannot read, ends the turn:
// passing it over would lose a fragment of a call's arguments without a word.
func TestStream_AnUnreadableKnownEventEndsTheTurn(t *testing.T) {
	events := rawStream(t,
		"event: message_start\ndata: "+framingStart+"\n\n"+
			"event: content_block_delta\ndata: {not json\n\n")
	last := events[len(events)-1]
	if !last.Done || last.Err == nil {
		t.Fatalf("the turn should end in a failure: %+v", last)
	}
	if _, ok := failure.As(last.Err); !ok {
		t.Errorf("failure is not classified: %v", last.Err)
	}
}

// A stream that was cut off after it began ends with what it delivered, and a
// frame it was in the middle of is not part of that.
func TestStream_ATruncatedStreamEndsWithWhatItDelivered(t *testing.T) {
	events := rawStream(t,
		"event: message_start\ndata: "+framingStart+"\n\n"+
			"event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n"+
			"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"half\"}}\n\n"+
			"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\" lost\"}}")
	last := events[len(events)-1]
	if !last.Done || last.Err != nil {
		t.Fatalf("last %+v", last)
	}
	if got := textOf(events); got != "half" {
		t.Errorf("text = %q, want half", got)
	}
}

// What a closing delta leaves out does not erase what the opening said.
func TestStream_AClosingDeltaWithNoUsageKeepsTheCounts(t *testing.T) {
	events := rawStream(t,
		"event: message_start\ndata: "+framingStart+"\n\n"+
			"event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n"+
			"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n")
	last := events[len(events)-1]
	if last.Usage == nil || last.Usage.PromptTokens != 3 || last.Usage.CompletionTokens != 1 {
		t.Errorf("usage = %+v, want the opening's 3 and 1", last.Usage)
	}
	if last.Stop != llm.StopEnd {
		t.Errorf("stop = %q", last.Stop)
	}
}
