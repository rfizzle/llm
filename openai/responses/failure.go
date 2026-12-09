package responses

import (
	"encoding/json"
	"io"
	"net/http"
	"strings"

	"github.com/rfizzle/llm/failure"
	"github.com/rfizzle/llm/internal/chatwire"
)

// maxErrorBody bounds how much of a refusal's body is read: enough for any
// envelope the API writes, and no more than a gateway's error page.
const maxErrorBody = 64 << 10

// httpError turns a response that is not a 200 into the refusal it carries,
// ready for the classifier, and closes the body. One reader serves both
// routes: the Responses error object, whose code and param say what was
// refused, is read as chat completions' is, and the plan route's admission
// layer, which writes a bare {"detail": "..."} in front of it, adds the two
// shapes the shared reader does not know. Its text is diagnostic only. The
// status, the request id and the wait the response asked for are kept either
// way.
func httpError(resp *http.Response) *failure.APIError {
	defer resp.Body.Close()
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, maxErrorBody))
	e := chatwire.ErrorFromBody(resp.StatusCode, resp.Header, raw)

	// The shared reader falls back to the whole body when the envelope has no
	// words; a code alone, or an admission layer's detail, is better words.
	if e.Message != strings.TrimSpace(string(raw)) {
		return e
	}
	var body struct {
		Detail json.RawMessage `json:"detail"`
	}
	switch {
	case e.Code != "":
		e.Message = e.Code
	case json.Unmarshal(raw, &body) == nil && len(body.Detail) > 0:
		var text string
		if json.Unmarshal(body.Detail, &text) == nil {
			e.Message = text
		} else {
			e.Message = string(body.Detail)
		}
	}
	return e
}
