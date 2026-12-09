package anthropic

import (
	"errors"
	"io"
	"reflect"
	"strings"
	"testing"

	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/failure"
)

func readFrames(t *testing.T, body string) (frames []sseFrame, lines int, err error) {
	t.Helper()
	r := newSSEReader(strings.NewReader(body), func() { lines++ })
	for {
		f, ok := r.next()
		if !ok {
			return frames, lines, r.err()
		}
		frames = append(frames, f)
	}
}

func TestSSE_Framing(t *testing.T) {
	for _, tc := range []struct {
		name string
		body string
		want []sseFrame
	}{
		{"one event", "event: a\ndata: {}\n\n", []sseFrame{{name: "a", data: []byte("{}")}}},
		{"carriage returns", "event: a\r\ndata: 1\r\n\r\n", []sseFrame{{name: "a", data: []byte("1")}}},
		{"data lines join with a newline", "event: a\ndata: 1\ndata: 2\n\n", []sseFrame{{name: "a", data: []byte("1\n2")}}},
		{"no space after the colon", "event:a\ndata:1\n\n", []sseFrame{{name: "a", data: []byte("1")}}},
		{"one space is dropped and no more", "event: a\ndata:  1\n\n", []sseFrame{{name: "a", data: []byte(" 1")}}},
		{"data with no name", "data: 1\n\n", []sseFrame{{data: []byte("1")}}},
		{"a comment is a frame of its own", ": hold\nevent: a\ndata: 1\n\n", []sseFrame{{comment: true}, {name: "a", data: []byte("1")}}},
		{"fields it has no use for", "id: 7\nretry: 100\nevent: a\ndata: 1\n\n", []sseFrame{{name: "a", data: []byte("1")}}},
		{"blank lines between events are nothing", "\n\nevent: a\ndata: 1\n\n\n\nevent: b\ndata: 2\n\n",
			[]sseFrame{{name: "a", data: []byte("1")}, {name: "b", data: []byte("2")}}},
		{"an event the body ended in the middle of is dropped", "event: a\ndata: 1\n\nevent: b\ndata: 2", []sseFrame{{name: "a", data: []byte("1")}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, _, err := readFrames(t, tc.body)
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(got, tc.want) {
				t.Errorf("frames = %+v, want %+v", got, tc.want)
			}
		})
	}
}

// Every line is a sign the wire is alive, the separators and the comments
// included.
func TestSSE_EveryLineIsALifeSign(t *testing.T) {
	_, lines, err := readFrames(t, ": hold\n\nevent: a\ndata: 1\n\n")
	if err != nil {
		t.Fatal(err)
	}
	if lines != 5 {
		t.Errorf("lines = %d, want 5", lines)
	}
}

// A line far past the scanner's default is one frame, since a single fragment
// of a tool call's arguments may be that large.
func TestSSE_ALongLineIsOneFrame(t *testing.T) {
	long := strings.Repeat("x", 1<<20)
	got, _, err := readFrames(t, "event: a\ndata: "+long+"\n\n")
	if err != nil || len(got) != 1 || len(got[0].data) != len(long) {
		t.Fatalf("frames %d, err %v", len(got), err)
	}
}

type failingReader struct{ err error }

func (r failingReader) Read([]byte) (int, error) { return 0, r.err }

// A body that breaks is not a body that ended.
func TestSSE_ABrokenBodyReportsWhy(t *testing.T) {
	r := newSSEReader(io.MultiReader(strings.NewReader("event: a\ndata: 1\n\n"), failingReader{io.ErrUnexpectedEOF}), func() {})
	if _, ok := r.next(); !ok {
		t.Fatal("the frame before the break is lost")
	}
	if _, ok := r.next(); ok {
		t.Fatal("a frame came out of a broken body")
	}
	if !errors.Is(r.err(), io.ErrUnexpectedEOF) {
		t.Errorf("err = %v", r.err())
	}
}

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
