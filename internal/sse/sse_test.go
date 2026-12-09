package sse

import (
	"bufio"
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

func readLineFrames(t *testing.T, body string) (frames []Frame, lines int, err error) {
	t.Helper()
	r := NewLineReader(strings.NewReader(body), func() { lines++ })
	for {
		f, ok := r.Next()
		if !ok {
			return frames, lines, r.Err()
		}
		frames = append(frames, f)
	}
}

func TestLineReader_Framing(t *testing.T) {
	for _, tc := range []struct {
		name string
		body string
		want []Frame
	}{
		{"a data line is a frame with no blank line after it", "data: 1\ndata: 2\n", []Frame{{Data: []byte("1")}, {Data: []byte("2")}}},
		{"the event name rides the lines after it", "event: a\ndata: 1\ndata: 2\n", []Frame{{Name: "a", Data: []byte("1")}, {Name: "a", Data: []byte("2")}}},
		{"a blank line forgets the name", "event: a\ndata: 1\n\ndata: 2\n", []Frame{{Name: "a", Data: []byte("1")}, {Data: []byte("2")}}},
		{"carriage returns", "data: 1\r\n\r\ndata: 2\r\n", []Frame{{Data: []byte("1")}, {Data: []byte("2")}}},
		{"no space after the colon", "data:1\n", []Frame{{Data: []byte("1")}}},
		{"a comment is a frame of its own", ": hold\ndata: 1\n", []Frame{{Comment: true}, {Data: []byte("1")}}},
		{"fields it has no use for", "id: 7\nretry: 100\ndata: 1\n", []Frame{{Data: []byte("1")}}},
		{"a fragment cut before its newline is dropped", "data: 1\ndata: 2", []Frame{{Data: []byte("1")}}},
		{"a comment cut before its newline is dropped", "data: 1\n: hol", []Frame{{Data: []byte("1")}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, _, err := readLineFrames(t, tc.body)
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(got, tc.want) {
				t.Errorf("frames = %+v, want %+v", got, tc.want)
			}
		})
	}
}

func TestLineReader_EveryLineIsALifeSign(t *testing.T) {
	_, lines, err := readLineFrames(t, ": hold\n\nevent: a\ndata: 1\n")
	if err != nil {
		t.Fatal(err)
	}
	if lines != 4 {
		t.Errorf("lines = %d, want 4", lines)
	}
}

func TestLineReader_ALongLineIsOneFrame(t *testing.T) {
	long := strings.Repeat("x", 1<<20)
	got, _, err := readLineFrames(t, "data: "+long+"\n")
	if err != nil || len(got) != 1 || len(got[0].Data) != len(long) {
		t.Fatalf("frames %d, err %v", len(got), err)
	}
}

func TestLineReader_ALineOverTheCapEndsTheBodyWithAnError(t *testing.T) {
	got, _, err := readLineFrames(t, "data: 1\ndata: "+strings.Repeat("x", maxLine+1)+"\n")
	if !errors.Is(err, bufio.ErrTooLong) || len(got) != 1 {
		t.Fatalf("frames %d, err %v", len(got), err)
	}
}

func TestLineReader_ABrokenBodyReportsWhy(t *testing.T) {
	r := NewLineReader(io.MultiReader(strings.NewReader("data: 1\n"), failingReader{io.ErrUnexpectedEOF}), func() {})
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

// An event whose data lines never stop, with no blank line to close it, ends
// the body with an error instead of growing without bound; an event that
// reaches the cap exactly is still delivered.
func TestReader_AnEventOverTheCapEndsTheBodyWithAnError(t *testing.T) {
	const capBytes = 64
	read := func(body string) ([]Frame, error) {
		r := NewReader(strings.NewReader(body), func() {})
		r.maxEvent = capBytes
		var frames []Frame
		for {
			f, ok := r.Next()
			if !ok {
				return frames, r.Err()
			}
			frames = append(frames, f)
		}
	}

	frames, err := read("data: 1\n\n" + strings.Repeat("data: xxxxxxxx\n", 100))
	if !errors.Is(err, ErrEventTooLarge) || len(frames) != 1 {
		t.Fatalf("frames %d, err %v", len(frames), err)
	}

	frames, err = read("data: " + strings.Repeat("x", capBytes) + "\n\n")
	if err != nil || len(frames) != 1 || len(frames[0].Data) != capBytes {
		t.Fatalf("an event at the cap: frames %d, err %v", len(frames), err)
	}
	if _, err = read("data: " + strings.Repeat("x", capBytes+1) + "\n\n"); !errors.Is(err, ErrEventTooLarge) {
		t.Fatalf("one byte over: err %v", err)
	}
}
