package chatwire

import (
	"io"
	"strings"
)

type countingBody struct {
	r io.Reader
	n *int
}

func (c countingBody) Read(p []byte) (int, error) {
	n, err := c.r.Read(p)
	*c.n += n
	return n, err
}

func (countingBody) Close() error { return nil }

func readCounter(s string, n *int) io.ReadCloser {
	return countingBody{r: strings.NewReader(s), n: n}
}
