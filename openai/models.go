package openai

import (
	"context"
	"sort"

	"github.com/rfizzle/llm/internal/chatwire"
	openai "github.com/sashabaranov/go-openai"
)

// ListModels enumerates an openai-compatible endpoint's models, sorted
// and filtered to the chat-capable ones.
func ListModels(ctx context.Context, c *openai.Client) ([]string, error) {
	list, err := c.ListModels(ctx)
	if err != nil {
		return nil, err
	}
	names := make([]string, 0, len(list.Models))
	for _, mdl := range list.Models {
		if mdl.ID != "" {
			names = append(names, mdl.ID)
		}
	}
	names = chatModels(names)
	sort.Strings(names)
	return names, nil
}

// chatModels drops the ids that name a non-chat family (internal/chatwire).
func chatModels(names []string) []string { return chatwire.ChatModels(names) }
