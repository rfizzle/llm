package gemini

import (
	"encoding/json"
	"time"
)

// The Gemini API's request and stream, as the API documents them. Each type
// here is only what this backend sends or reads: a field the backend never
// sets has no place in it, and one it never reads is left to the decoder to
// pass over.

// generateRequest is the body of one generation. The model is named in the
// address, not here, and a streaming call is the only kind this backend makes.
//
// The system instruction, the tools and the tool configuration are the
// request's own fields, beside the generation's settings and not inside them.
// The API ignores a field it does not know, so one placed at the wrong level
// is not refused: it quietly does nothing.
type generateRequest struct {
	Contents          []content        `json:"contents"`
	SystemInstruction *content         `json:"systemInstruction,omitempty"`
	Tools             []tool           `json:"tools,omitempty"`
	ToolConfig        *toolConfig      `json:"toolConfig,omitempty"`
	GenerationConfig  generationConfig `json:"generationConfig,omitzero"`
	// CachedContent names a cache the head of the request lives in. While it
	// is set, the head is not repeated: the API refuses both.
	CachedContent string `json:"cachedContent,omitempty"`
}

// content is one turn of the conversation, or the system instruction.
type content struct {
	Role  string `json:"role,omitempty"`
	Parts []part `json:"parts,omitempty"`
}

// part is one piece of a turn. A turn's parts are text, inline bytes, a
// function call the model made or the answer to one; thinking is text marked
// as a thought.
type part struct {
	Text    string `json:"text,omitempty"`
	Thought bool   `json:"thought,omitempty"`
	// ThoughtSignature is opaque to this backend and has to come back on the
	// part it arrived on. The API spells it as standard, padded base64, which
	// is what a []byte is on the wire.
	ThoughtSignature []byte            `json:"thoughtSignature,omitempty"`
	InlineData       *blob             `json:"inlineData,omitempty"`
	FunctionCall     *functionCall     `json:"functionCall,omitempty"`
	FunctionResponse *functionResponse `json:"functionResponse,omitempty"`
}

// blob is bytes carried inline, as standard base64.
type blob struct {
	MIMEType string `json:"mimeType,omitempty"`
	Data     []byte `json:"data,omitempty"`
}

// functionCall is a call the model made. Its arguments are the JSON the model
// wrote, kept as written: decoding them into a map and encoding them again
// would round a large integer through a float.
type functionCall struct {
	ID   string          `json:"id,omitempty"`
	Name string          `json:"name,omitempty"`
	Args json.RawMessage `json:"args,omitempty"`
}

// functionResponse is the answer to a call, addressed by the function's name.
type functionResponse struct {
	Name     string                 `json:"name,omitempty"`
	Response map[string]any         `json:"response,omitempty"`
	Parts    []functionResponsePart `json:"parts,omitempty"`
}

// functionResponsePart is media a function's answer carries beside its text.
type functionResponsePart struct {
	InlineData *blob `json:"inlineData,omitempty"`
}

// tool holds the function declarations a request offers.
type tool struct {
	FunctionDeclarations []functionDeclaration `json:"functionDeclarations,omitempty"`
}

// functionDeclaration names one tool. Its parameters are a JSON Schema as the
// caller wrote it, in the field the API reads one from: the OpenAPI subset the
// older field holds drops the keys a strict schema is made of.
type functionDeclaration struct {
	Name                 string          `json:"name,omitempty"`
	Description          string          `json:"description,omitempty"`
	ParametersJSONSchema json.RawMessage `json:"parametersJsonSchema,omitempty"`
}

type toolConfig struct {
	FunctionCallingConfig *functionCallingConfig `json:"functionCallingConfig,omitempty"`
}

type functionCallingConfig struct {
	Mode string `json:"mode,omitempty"`
}

// generationConfig is the request's settings.
type generationConfig struct {
	// Temperature is narrowed to the width the API reads.
	Temperature      *float32 `json:"temperature,omitempty"`
	MaxOutputTokens  int      `json:"maxOutputTokens,omitempty"`
	ResponseMIMEType string   `json:"responseMimeType,omitempty"`
	// ResponseJSONSchema is ignored by the API without the mime type beside it.
	ResponseJSONSchema json.RawMessage `json:"responseJsonSchema,omitempty"`
	ThinkingConfig     *thinkingConfig `json:"thinkingConfig,omitempty"`
}

// thinkingConfig is one of the two controls a generation takes: a named level
// or a token budget.
type thinkingConfig struct {
	ThinkingBudget *int   `json:"thinkingBudget,omitempty"`
	ThinkingLevel  string `json:"thinkingLevel,omitempty"`
}

// chunk is one data frame of the stream.
type chunk struct {
	Candidates    []candidate    `json:"candidates"`
	UsageMetadata *usageMetadata `json:"usageMetadata"`
	// PromptFeedback is set when the API judged the prompt itself.
	PromptFeedback *promptFeedback `json:"promptFeedback"`
	// Error is set on a chunk that reports the request failing after the
	// stream had begun.
	Error *errorBody `json:"error"`
}

// promptFeedback is the API's verdict on a prompt. A prompt it refused to
// answer has a block reason and no candidate at all.
type promptFeedback struct {
	BlockReason string `json:"blockReason"`
}

// candidate is one answer in a chunk. Only the first is ever read: the
// backend asks for one.
type candidate struct {
	Content      *content `json:"content"`
	FinishReason string   `json:"finishReason"`
}

// usageMetadata is a chunk's token counts. The cached count is left out of the
// response when it is zero. The candidates' count leaves out the tokens the
// model spent thinking, which are counted apart and billed as output.
type usageMetadata struct {
	PromptTokenCount        int `json:"promptTokenCount"`
	CandidatesTokenCount    int `json:"candidatesTokenCount"`
	CachedContentTokenCount int `json:"cachedContentTokenCount"`
	ThoughtsTokenCount      int `json:"thoughtsTokenCount"`
}

// createCacheRequest is the body of a call that makes a cached content: the
// model, how long it is to live and the part of a request that does not
// change.
type createCacheRequest struct {
	Model string `json:"model"`
	// TTL is a duration as the API spells one: whole seconds with an s after
	// them. Left out, the API keeps the content for an hour.
	TTL string `json:"ttl,omitempty"`
	cacheHead
}

// cacheHead is the stable portion of a request a cached content owns.
type cacheHead struct {
	SystemInstruction *content    `json:"systemInstruction,omitempty"`
	Tools             []tool      `json:"tools,omitempty"`
	ToolConfig        *toolConfig `json:"toolConfig,omitempty"`
}

// cachedContent is what making one answers with; the name is what a request
// refers to it by.
type cachedContent struct {
	Name       string    `json:"name"`
	ExpireTime time.Time `json:"expireTime"`
}

// errorBody is the API's account of a refusal.
type errorBody struct {
	// Code is the HTTP status the failure would have had. An error on an
	// open stream has no status of its own, so this is the only one there is.
	Code    int    `json:"code"`
	Message string `json:"message"`
	Status  string `json:"status"`
	// Details are the typed notes an error carries. Only the one that names a
	// wait is read.
	Details []errorDetail `json:"details"`
}

// errorDetail is one of an error's details. The API writes a retry delay as a
// duration string in seconds, such as "34s" or "34.5s".
type errorDetail struct {
	Type       string `json:"@type"`
	RetryDelay string `json:"retryDelay"`
}
