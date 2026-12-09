package chatwire

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"sort"
	"strings"

	"github.com/rfizzle/llm/internal/httpclient"
)

// maxModelsBody bounds the model list read: a few hundred bytes a model, and
// an endpoint answering with something enormous is dropped rather than held.
const maxModelsBody = 1 << 20

// Client sends the chat-completions dialect's requests. Each is sent once.
type Client struct {
	// HTTP carries the traffic.
	HTTP *http.Client
	// BaseURL is where the API is served, without a trailing slash.
	BaseURL string
	// APIKey is sent as a bearer token; empty sends no Authorization header,
	// which is a local runtime or a profile route that authenticates by its
	// transport.
	APIKey string
}

// Open sends a chat completion and returns the response, whose body is the
// event stream. A response that is not a 200 is the refusal it carries, as a
// *failure.APIError, with its body closed. A 3xx is one too: the client a
// backend sends through is the one that does not follow redirects.
func (c *Client) Open(ctx context.Context, req *Request) (*http.Response, error) {
	body, err := json.Marshal(req)
	if err != nil {
		return nil, err
	}
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, c.BaseURL+"/chat/completions", bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	httpReq.Header.Set("Content-Type", "application/json")
	httpReq.Header.Set("Accept", "text/event-stream")
	c.authorize(httpReq)
	resp, err := c.HTTP.Do(httpReq)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != http.StatusOK {
		return nil, httpError(resp)
	}
	return resp, nil
}

func (c *Client) authorize(req *http.Request) {
	if c.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+c.APIKey)
	}
}

// Models enumerates the endpoint's models from GET {base}/models, sorted and
// filtered to the chat-capable ones.
func (c *Client) Models(ctx context.Context) ([]string, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.BaseURL+"/models", nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Accept", "application/json")
	c.authorize(req)
	resp, err := c.HTTP.Do(req)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != http.StatusOK {
		return nil, httpError(resp)
	}
	defer resp.Body.Close()
	var list struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if err := json.NewDecoder(io.LimitReader(resp.Body, maxModelsBody)).Decode(&list); err != nil {
		return nil, fmt.Errorf("cannot unmarshal the model list: %w", err)
	}
	names := make([]string, 0, len(list.Data))
	for _, m := range list.Data {
		if m.ID != "" {
			names = append(names, m.ID)
		}
	}
	names = ChatModels(names)
	sort.Strings(names)
	return names, nil
}

// NewClient is a client over h, which is copied so it never follows a redirect
// (internal/httpclient); nil is a plain one. The trailing slash of baseURL is
// dropped, since the paths are appended to it.
func NewClient(h *http.Client, baseURL, apiKey string) Client {
	return Client{HTTP: httpclient.NoRedirect(h), BaseURL: strings.TrimRight(baseURL, "/"), APIKey: apiKey}
}
