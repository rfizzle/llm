package openai

import (
	"encoding/json"
)

// callPiece is one call's fragment in a stream chunk, as the endpoint writes
// it: the first piece of a call names it, the rest carry only arguments.
type callPiece struct {
	Index *int
	ID    string
	Name  string
	Args  string
}

// frame is one `data:` line of a chat-completions stream: a chunk with one
// choice carrying the words, the call fragments and the finish reason it was
// given.
func frame(content, finish string, calls ...callPiece) string {
	delta := map[string]any{}
	if content != "" {
		delta["content"] = content
	}
	if len(calls) > 0 {
		var list []map[string]any
		for _, c := range calls {
			fn := map[string]any{}
			if c.Name != "" {
				fn["name"] = c.Name
			}
			fn["arguments"] = c.Args
			entry := map[string]any{"function": fn}
			if c.Index != nil {
				entry["index"] = *c.Index
			}
			if c.ID != "" {
				entry["id"] = c.ID
			}
			list = append(list, entry)
		}
		delta["tool_calls"] = list
	}
	choice := map[string]any{"index": 0, "delta": delta}
	if finish != "" {
		choice["finish_reason"] = finish
	}
	raw, _ := json.Marshal(map[string]any{"choices": []any{choice}})
	return "data: " + string(raw) + "\n\n"
}
