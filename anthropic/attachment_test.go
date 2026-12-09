package anthropic

import (
	"strings"
	"testing"

	"github.com/rfizzle/llm"
	"github.com/rfizzle/llm/attachment"
	"github.com/rfizzle/llm/internal/llmtest"
)

func TestToAnthropicMessages_ImageLeadsTheMessage(t *testing.T) {
	_, out := toAnthropicMessages([]llm.Message{{
		Role:        llm.RoleUser,
		Content:     "what is wrong here?",
		Attachments: []attachment.Attachment{llmtest.PNG, llmtest.Notes},
	}})
	if len(out) != 1 {
		t.Fatalf("got %d messages, want 1", len(out))
	}
	blocks := out[0].Content
	if len(blocks) != 5 {
		t.Fatalf("got %d blocks, want a label and the bytes per attachment, then the sentence", len(blocks))
	}
	img, ok := blocks[1].(*imageBlock)
	if !ok {
		t.Fatal("the image should lead the message")
	}
	if img.Source.Data != llmtest.PNG.Base64() {
		t.Fatal("image block does not carry the bytes")
	}
	if text, ok := blocks[4].(*textBlock); !ok || text.Text != "what is wrong here?" {
		t.Fatal("the sentence should come last")
	}
}

func TestToAnthropicMessages_EmptySentenceStillSendsOneBlock(t *testing.T) {
	// Attaching and pressing enter with nothing typed must not produce a
	// message with no content at all, which the API rejects.
	_, out := toAnthropicMessages([]llm.Message{{Role: llm.RoleUser, Attachments: []attachment.Attachment{llmtest.PNG}}})
	if len(out) != 1 || len(out[0].Content) != 2 {
		t.Fatalf("got %#v", out)
	}
	if _, ok := out[0].Content[1].(*imageBlock); !ok {
		t.Fatalf("got %#v", out)
	}
	// And a message with no attachments keeps its single text block.
	_, plain := toAnthropicMessages([]llm.Message{{Role: llm.RoleUser, Content: "hi"}})
	if _, ok := plain[0].Content[0].(*textBlock); len(plain[0].Content) != 1 || !ok {
		t.Fatal("a plain message should still be one text block")
	}
}

func TestAudioDegradesOnTheDialectsWithNoPartForIt(t *testing.T) {
	// The Messages API takes no recording at all.
	_, out := toAnthropicMessages([]llm.Message{{Role: llm.RoleUser, Attachments: []attachment.Attachment{llmtest.MP3}}})
	block, ok := out[0].Content[1].(*textBlock)
	if !ok || !strings.Contains(block.Text, "could not be sent") {
		t.Fatalf("anthropic block = %#v", out[0].Content[1])
	}
}

func TestToAnthropicMessages_LabelLeadsEachAttachment(t *testing.T) {
	for _, tc := range llmtest.LabelledCases(t) {
		t.Run(tc.Name, func(t *testing.T) {
			_, out := toAnthropicMessages([]llm.Message{{
				Role: llm.RoleUser, Content: tc.Att.Handle + " shows it", Attachments: []attachment.Attachment{tc.Att},
			}})
			blocks := out[0].Content
			if len(blocks) != 3 {
				t.Fatalf("got %d blocks, want label, bytes, sentence", len(blocks))
			}
			if label, ok := blocks[0].(*textBlock); !ok || label.Text != tc.Label {
				t.Fatalf("first block = %#v, want the label %q", blocks[0], tc.Label)
			}
			switch tc.Att.Kind {
			case attachment.Image:
				if _, ok := blocks[1].(*imageBlock); !ok {
					t.Fatal("the picture should follow its label")
				}
			case attachment.Document:
				if _, ok := blocks[1].(*documentBlock); !ok {
					t.Fatal("the document should follow its label")
				}
			default:
				if text, ok := blocks[1].(*textBlock); !ok || !strings.Contains(text.Text, `<attachment name="`+tc.Att.Name+`"`) {
					t.Fatalf("the text attachment should keep its wrapper: %#v", blocks[1])
				}
			}
			if sentence, ok := blocks[2].(*textBlock); !ok || sentence.Text != tc.Att.Handle+" shows it" {
				t.Fatal("the sentence should come last")
			}
		})
	}
}
