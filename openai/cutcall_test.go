package openai

import (
	"testing"

	"github.com/rfizzle/llm"
)

const (
	callOpenChunk = `data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"read_file","arguments":"{\"path\":\"a\"}"}}]}}]}` + "\n\n"
	secondOpen    = `data: {"choices":[{"index":1,"delta":{"tool_calls":[{"index":1,"id":"c2","function":{"name":"read_file","arguments":"{\"pa"}}]}}]}` + "\n\n"
)

// A call is delivered whole or not at all, whichever way the stream ended: a
// body cut inside a call carries the calls that were finished and no more.
func TestStreamCut_InsideACallKeepsOnlyTheWholeOnes(t *testing.T) {
	for name, tail := range map[string]string{
		"no finish reason and no sentinel": "",
		"a sentinel and no finish reason":  "data: [DONE]\n\n",
		"a finish reason of tool_calls":    `data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}` + "\n\ndata: [DONE]\n\n",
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
	_, last := streamTurn(t, secondOpen+`data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}`+"\n\ndata: [DONE]\n\n")
	if last.Err != nil || len(last.ToolCalls) != 0 || last.ToolCalls != nil {
		t.Errorf("last %+v", last)
	}
	if last.Stop != llm.StopTool {
		t.Errorf("stop = %q, want the one the stream named", last.Stop)
	}
}
