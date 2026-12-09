// Package sse reads a text/event-stream body a frame at a time.
//
// It is the framing every backend that reads a stream shares. Read an event at
// a time, a blank line dispatches an event and an event the body ended in the
// middle of is dropped. Read a data line at a time, for a dialect that sends
// one whole JSON object per line, each newline-terminated data line is a
// frame as soon as it is read and a line the body ended in the middle of is
// dropped. Either way a comment is a frame of its own, and every line read is
// a sign the wire is alive. What a frame's data means is for the backend to
// say.
//
// It also holds the failure for a reply that was no stream at all, with the
// first bytes of what it was, so every backend says the same thing about it.
package sse
