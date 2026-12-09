package chatwire

import (
	"testing"

	"github.com/rfizzle/llm"
)

func TestToolCallSet_AssemblesEveryCallItOpened(t *testing.T) {
	// A stream that broke mid-accumulation leaves calls in both states: one
	// the model finished, and one opened by an index whose id never arrived.
	// Both are assembled, in the order they were opened, and which of them is
	// whole enough to run is judged once, afterwards.
	set := newToolCallSet()
	first, second := 1, 2
	open := toolCallDelta{Index: &first, ID: "a"}
	open.Function.Name, open.Function.Arguments = "read_file", "{}"
	partial := toolCallDelta{Index: &second}
	partial.Function.Arguments = `{"path":`
	for _, chunk := range []toolCallDelta{open, partial} {
		if _, err := set.accumulate(chunk); err != nil {
			t.Fatalf("accumulating %+v: %v", chunk, err)
		}
	}

	calls := set.calls()
	if len(calls) != 2 || calls[0].ID != "a" || calls[1].ID != "" {
		t.Fatalf("both calls should survive the assembly in order, got %+v", calls)
	}
	if whole := llm.CompletedToolCalls(calls); len(whole) != 1 || whole[0].ID != "a" {
		t.Fatalf("only the finished call is runnable, got %+v", whole)
	}
}

// A large tool argument arrives as a very long run of very small fragments —
// a rewritten file is hundreds of kilobytes in pieces of a few dozen bytes —
// and it is assembled on the goroutine reading the wire, so the cost of
// assembling it is time the stream is not being read. Growing a string per
// fragment made that quadratic.
func BenchmarkToolCallSetAccumulate(b *testing.B) {
	const (
		fragment  = "0123456789abcdefghijklmnopqrstuvwxyz0123" // 40 bytes
		fragments = 300_000 / len(fragment)
	)
	index := 0
	opening := toolCallDelta{Index: &index, ID: "call_abc"}
	opening.Function.Name = "write_file"
	piece := toolCallDelta{Index: &index}
	piece.Function.Arguments = fragment
	b.ReportAllocs()
	for b.Loop() {
		set := newToolCallSet()
		if _, err := set.accumulate(opening); err != nil {
			b.Fatal(err)
		}
		for i := 0; i < fragments; i++ {
			if _, err := set.accumulate(piece); err != nil {
				b.Fatal(err)
			}
		}
		if n := len(set.calls()[0].Arguments); n != fragments*len(fragment) {
			b.Fatalf("assembled %d bytes", n)
		}
	}
}
