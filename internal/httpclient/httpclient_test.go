package httpclient

import (
	"errors"
	"net/http"
	"strconv"
	"strings"
	"testing"
	"time"
)

func TestNoRedirect_CopiesAndNeverMutates(t *testing.T) {
	rt := http.DefaultTransport
	in := &http.Client{Transport: rt, Timeout: time.Second}
	out := NoRedirect(in)
	if out == in {
		t.Fatal("the caller's client was returned, not a copy")
	}
	if in.CheckRedirect != nil {
		t.Error("the caller's client was changed")
	}
	if out.Transport != rt || out.Timeout != time.Second {
		t.Error("the copy lost the caller's transport or timeout")
	}
	if err := out.CheckRedirect(nil, nil); !errors.Is(err, http.ErrUseLastResponse) {
		t.Errorf("CheckRedirect = %v, want ErrUseLastResponse", err)
	}
}

func TestNoRedirect_NilIsAPlainClient(t *testing.T) {
	out := NoRedirect(nil)
	if out == nil || out.CheckRedirect == nil {
		t.Fatal("a nil client did not become one that refuses redirects")
	}
}

func TestRefused_NamesTheStatusAndWhereItPointed(t *testing.T) {
	to := http.Header{"Location": {"https://elsewhere.test/v1/chat"}}
	for _, status := range []int{301, 302, 303, 307, 308} {
		got := Refused(status, to)
		if !strings.Contains(got, strconv.Itoa(status)) || !strings.Contains(got, "https://elsewhere.test/v1/chat") {
			t.Errorf("%d: %q", status, got)
		}
	}
	if got := Refused(307, http.Header{}); got == "" || strings.Contains(got, "redirect to ") {
		t.Errorf("a redirect naming no address: %q", got)
	}
	for _, status := range []int{200, 304, 400, 404, 500} {
		if got := Refused(status, to); got != "" {
			t.Errorf("%d is not a refused redirect: %q", status, got)
		}
	}
}
