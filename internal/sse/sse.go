package sse

import (
	"bufio"
	"bytes"
	"errors"
	"io"
)

// maxLine bounds one line of the stream. A single frame carries a whole
// argument fragment or a signature, far past the scanner's 64 KiB default; the
// buffer starts small and grows only as far as a line needs.
const maxLine = 32 << 20

// ErrEventTooLarge is why a body ended whose one event gathered more data
// than a line may hold.
var ErrEventTooLarge = errors.New("sse: event data over the size cap")

// Frame is one thing read off the stream: a comment, which a gateway
// writes to hold a quiet stream open, or an event with the name and data its
// lines gave it.
type Frame struct {
	// Comment is set for a comment, which carries nothing else.
	Comment bool
	// Name is the event line, empty where the event had none.
	Name string
	// Data is the data lines joined by a newline.
	Data []byte
}

// Reader reads a text/event-stream body a frame at a time.
type Reader struct {
	scan *bufio.Scanner
	// alive is called for every line read, blank separators and comments
	// included: what the idle deadline watches for is silence on the wire.
	alive func()

	// byLine delivers each data line as a frame of its own (NewLineReader).
	byLine bool

	name    string
	data    []byte
	hasData bool

	// maxEvent bounds the data one event may gather from its lines; a body
	// that never sends the blank line would otherwise grow it for as long as
	// the lines keep the idle deadline alive.
	maxEvent int
	err      error
}

// NewReader reads r, and calls alive for every line it reads.
func NewReader(r io.Reader, alive func()) *Reader {
	scan := bufio.NewScanner(r)
	scan.Buffer(make([]byte, 0, 4096), maxLine)
	return &Reader{scan: scan, alive: alive, maxEvent: maxLine}
}

// NewLineReader reads r a data line at a time, for the dialects that send one
// whole JSON object per data line and so do not depend on a blank line
// arriving: each newline-terminated data line is a frame as soon as it is
// read, carrying the most recent event name if one was seen. A blank line only
// forgets that name, a comment is a frame, and a last fragment the body ended
// in the middle of is dropped, not delivered half-read. Alive and the line cap
// are as NewReader's.
func NewLineReader(r io.Reader, alive func()) *Reader {
	scan := bufio.NewScanner(r)
	scan.Buffer(make([]byte, 0, 4096), maxLine)
	scan.Split(scanTerminatedLines)
	return &Reader{scan: scan, alive: alive, byLine: true}
}

// scanTerminatedLines is bufio.ScanLines without its last token: bytes the
// body ended after, with no newline, are not a line.
func scanTerminatedLines(data []byte, atEOF bool) (advance int, token []byte, err error) {
	i := bytes.IndexByte(data, '\n')
	if i < 0 {
		return 0, nil, nil
	}
	return i + 1, bytes.TrimSuffix(data[:i], []byte("\r")), nil
}

// Next returns the next frame and false once the body has ended. An event is
// dispatched by the blank line that closes it, so one the body ended in the
// middle of is dropped, not delivered half-read.
func (r *Reader) Next() (frame Frame, ok bool) {
	if r.err != nil {
		return Frame{}, false
	}
	for r.scan.Scan() {
		r.alive()
		line := r.scan.Bytes()
		if r.byLine {
			if frame, ok := r.nextLine(line); ok {
				return frame, true
			}
			continue
		}
		if len(line) == 0 {
			if r.name == "" && !r.hasData {
				continue
			}
			frame = Frame{Name: r.name, Data: r.data}
			r.name, r.data, r.hasData = "", nil, false
			return frame, true
		}

		field, value, _ := bytes.Cut(line, []byte(":"))
		if len(value) > 0 && value[0] == ' ' {
			value = value[1:]
		}
		switch string(field) {
		case "":
			// ": something" is a comment, and a comment is the gateway
			// saying it is still there.
			return Frame{Comment: true}, true
		case "event":
			r.name = string(value)
		case "data":
			grown := len(r.data) + len(value)
			if r.hasData {
				grown++
			}
			if grown > r.maxEvent {
				r.err = ErrEventTooLarge
				r.data = nil
				return Frame{}, false
			}
			if r.hasData {
				r.data = append(r.data, '\n')
			}
			r.data = append(r.data, value...)
			r.hasData = true
		}
	}
	return Frame{}, false
}

// nextLine reads one line in the line way: a frame for a data line or a
// comment, nothing for anything else.
func (r *Reader) nextLine(line []byte) (Frame, bool) {
	if len(line) == 0 {
		r.name = ""
		return Frame{}, false
	}
	field, value, _ := bytes.Cut(line, []byte(":"))
	if len(value) > 0 && value[0] == ' ' {
		value = value[1:]
	}
	switch string(field) {
	case "":
		return Frame{Comment: true}, true
	case "event":
		r.name = string(value)
	case "data":
		// The scanner reuses its buffer for the next line.
		return Frame{Name: r.name, Data: append([]byte(nil), value...)}, true
	}
	return Frame{}, false
}

// Err is why the body ended, nil for a clean end.
func (r *Reader) Err() error {
	if r.err != nil {
		return r.err
	}
	return r.scan.Err()
}
