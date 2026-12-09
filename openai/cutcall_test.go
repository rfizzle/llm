package openai

import (
	"testing"

	"github.com/rfizzle/llm"
)

const (
	callOpenChunk = `data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"read_file","arguments":"{\"path\":\"a\"}"}}]}}]}` + "\n\n"
	secondOpen    = `data: {"choices":[{"index":1,"delta":{"tool_calls":[{"index":1,"id":"c2","function":{"name":"read_file","arguments":"{\"pa"}}]}}]}` + "\n\n"
)

// A body that ended with no finish reason may have been cut inside a call, so
// it carries the calls that were whole and no more.
func TestStreamCut_InsideACallKeepsOnlyTheWholeOnes(t *testing.T) {
	for name, tail := range map[string]string{
		"no finish reason and no sentinel": "",
		"a sentinel and no finish reason":  "data: [DONE]\n\n",
	} {
		t.Run(name, func(t *testing.T) {
			text, last := streamTurn(t, said+callOpenChunk+secondOpen+tail)
			if last.Err != nil || !last.Done {
				t.Fatalf("last %+v", last)
			}
			if text != "partial" || len(last.ToolCalls) != 1 || last.ToolCalls[0].ID != "c1" {
				t.Errorf("text %q, calls %+v", text, last.ToolCalls)
			}
			if whole := llm.CompletedToolCalls(last.ToolCalls); len(whole) != len(last.ToolCalls) {
				t.Errorf("a call that was not whole was delivered: %+v", last.ToolCalls)
			}
		})
	}
}

func TestStreamCut_APartialCallAloneLeavesNoCalls(t *testing.T) {
	_, last := streamTurn(t, secondOpen+"data: [DONE]\n\n")
	if last.Err != nil || len(last.ToolCalls) != 0 || last.ToolCalls != nil {
		t.Errorf("last %+v", last)
	}
}

// A call the model finished, with a finish reason of tool_calls after it, is
// delivered with its arguments as written even where they do not parse: the
// application answers the model that they were invalid.
func TestStreamFinished_ACallWithArgumentsThatDoNotParseIsDelivered(t *testing.T) {
	_, last := streamTurn(t, said+callOpenChunk+secondOpen+`data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}`+"\n\ndata: [DONE]\n\n")
	if last.Err != nil || !last.Done || last.Stop != llm.StopTool {
		t.Fatalf("last %+v", last)
	}
	if len(last.ToolCalls) != 2 || last.ToolCalls[1].ID != "c2" || last.ToolCalls[1].Arguments != `{"pa` {
		t.Errorf("calls = %+v, want both as written", last.ToolCalls)
	}
}

// At the ceiling the model may have stopped inside a call, so the calls are
// judged by whether they parse again.
func TestStreamCeiling_ACallThatDoesNotParseIsDropped(t *testing.T) {
	_, last := streamTurn(t, said+callOpenChunk+secondOpen+`data: {"choices":[{"index":0,"delta":{},"finish_reason":"length"}]}`+"\n\ndata: [DONE]\n\n")
	if last.Stop != llm.StopLength || len(last.ToolCalls) != 1 || last.ToolCalls[0].ID != "c1" {
		t.Errorf("last %+v", last)
	}
}
