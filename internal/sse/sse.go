package sse

import (
	"bufio"
	"bytes"
	"io"
)

// maxLine bounds one line of the stream. A single frame carries a whole
// argument fragment or a signature, far past the scanner's 64 KiB default; the
// buffer starts small and grows only as far as a line needs.
const maxLine = 32 << 20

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

	name    string
	data    []byte
	hasData bool
}

// NewReader reads r, and calls alive for every line it reads.
func NewReader(r io.Reader, alive func()) *Reader {
	scan := bufio.NewScanner(r)
	scan.Buffer(make([]byte, 0, 4096), maxLine)
	return &Reader{scan: scan, alive: alive}
}

// Next returns the next frame and false once the body has ended. An event is
// dispatched by the blank line that closes it, so one the body ended in the
// middle of is dropped, not delivered half-read.
func (r *Reader) Next() (frame Frame, ok bool) {
	for r.scan.Scan() {
		r.alive()
		line := r.scan.Bytes()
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
			if r.hasData {
				r.data = append(r.data, '\n')
			}
			r.data = append(r.data, value...)
			r.hasData = true
		}
	}
	return Frame{}, false
}

// Err is why the body ended, nil for a clean end.
func (r *Reader) Err() error { return r.scan.Err() }
