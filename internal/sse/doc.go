// Package sse reads a text/event-stream body a frame at a time.
//
// It is the framing the Anthropic and Gemini backends share: a blank line
// dispatches an event, an event the body ended in the middle of is dropped, a
// comment is a frame of its own, and every line read is a sign the wire is
// alive. What a frame's data means is for the backend to say.
package sse
