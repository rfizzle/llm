package sse

import (
	"errors"
	"io"
	"reflect"
	"strings"
	"testing"
)

func readFrames(t *testing.T, body string) (frames []Frame, lines int, err error) {
	t.Helper()
	r := NewReader(strings.NewReader(body), func() { lines++ })
	for {
		f, ok := r.Next()
		if !ok {
			return frames, lines, r.Err()
		}
		frames = append(frames, f)
	}
}

func TestSSE_Framing(t *testing.T) {
	for _, tc := range []struct {
		name string
		body string
		want []Frame
	}{
		{"one event", "event: a\ndata: {}\n\n", []Frame{{Name: "a", Data: []byte("{}")}}},
		{"carriage returns", "event: a\r\ndata: 1\r\n\r\n", []Frame{{Name: "a", Data: []byte("1")}}},
		{"data lines join with a newline", "event: a\ndata: 1\ndata: 2\n\n", []Frame{{Name: "a", Data: []byte("1\n2")}}},
		{"no space after the colon", "event:a\ndata:1\n\n", []Frame{{Name: "a", Data: []byte("1")}}},
		{"one space is dropped and no more", "event: a\ndata:  1\n\n", []Frame{{Name: "a", Data: []byte(" 1")}}},
		{"data with no name", "data: 1\n\n", []Frame{{Data: []byte("1")}}},
		{"a comment is a frame of its own", ": hold\nevent: a\ndata: 1\n\n", []Frame{{Comment: true}, {Name: "a", Data: []byte("1")}}},
		{"fields it has no use for", "id: 7\nretry: 100\nevent: a\ndata: 1\n\n", []Frame{{Name: "a", Data: []byte("1")}}},
		{"blank lines between events are nothing", "\n\nevent: a\ndata: 1\n\n\n\nevent: b\ndata: 2\n\n",
			[]Frame{{Name: "a", Data: []byte("1")}, {Name: "b", Data: []byte("2")}}},
		{"an event the body ended in the middle of is dropped", "event: a\ndata: 1\n\nevent: b\ndata: 2", []Frame{{Name: "a", Data: []byte("1")}}},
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
	if err != nil || len(got) != 1 || len(got[0].Data) != len(long) {
		t.Fatalf("frames %d, err %v", len(got), err)
	}
}

type failingReader struct{ err error }

func (r failingReader) Read([]byte) (int, error) { return 0, r.err }

// A body that breaks is not a body that ended.
func TestSSE_ABrokenBodyReportsWhy(t *testing.T) {
	r := NewReader(io.MultiReader(strings.NewReader("event: a\ndata: 1\n\n"), failingReader{io.ErrUnexpectedEOF}), func() {})
	if _, ok := r.Next(); !ok {
		t.Fatal("the frame before the break is lost")
	}
	if _, ok := r.Next(); ok {
		t.Fatal("a frame came out of a broken body")
	}
	if !errors.Is(r.Err(), io.ErrUnexpectedEOF) {
		t.Errorf("err = %v", r.Err())
	}
}
