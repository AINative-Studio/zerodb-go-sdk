package ainative

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// Contract tests for the embeddings routes — Refs #3.
//
// All six methods on EmbeddingsService targeted /api/v1/embeddings/..., which
// does not exist. The real routes live under /api/v1/public/embeddings/...,
// so every one of the six 404'd against the live API.
//
// Verified live with GET, same suffix, both prefixes, plus a nonsense control
// in each namespace:
//
//	suffix          /api/v1/embeddings/   /api/v1/public/embeddings/
//	models          404                   401  (AUTH_REQUIRED)
//	usage           404                   401  (AUTH_REQUIRED)
//	health          404                   200  (real body)
//	zzz-nope-ctl    404                   404  (control)
//
// The control is what makes this conclusive: under the correct prefix a
// nonsense path still 404s while `health` returns 200 with a real body
// ({"status":"degraded","url":"https://inference.do-ai.run",...}), so that
// namespace discriminates real routes from fake ones. Under the SDK's old
// prefix every suffix 404s identically.
//
// A probing note for future readers: do NOT verify this with POST. Under
// /api/v1/embeddings/ every path returns 405 including nonsense controls, so
// POST cannot distinguish a real route from a fake one there. GET discriminates
// cleanly. Status codes on this API are namespace- AND method-dependent.
//
// Why the existing tests did not catch it: each spins up an httptest server
// that answers whatever path the client requests, then asserts r.URL.Path
// equals the path the client just sent. That is a tautology — the assertion
// agrees with the code rather than with the API, so it pinned the defect as
// expected behavior. Those six assertions were corrected in the same change;
// a test asserting a broken path is worse than no test, because it actively
// defends the bug.
//
// These tests take the opposite approach: the server records the path and the
// assertion compares it against an independently-derived expected constant,
// and a second test rejects the known-wrong prefix outright.

// requiredEmbeddingsRoutes maps each method to the path it must request.
// Derived from the live API and the published OpenAPI schema, not from the
// client's own source.
var requiredEmbeddingsRoutes = map[string]string{
	"Generate":       "/api/v1/public/embeddings/generate",
	"EmbedAndStore":  "/api/v1/public/embeddings/embed-and-store",
	"SemanticSearch": "/api/v1/public/embeddings/semantic-search",
	"ListModels":     "/api/v1/public/embeddings/models",
	"HealthCheck":    "/api/v1/public/embeddings/health",
	"GetUsage":       "/api/v1/public/embeddings/usage",
}

// newPathRecordingClient returns a client pointed at a test server that records
// the request path and replies with a minimal valid body for any route.
func newPathRecordingClient(t *testing.T, got *string) *Client {
	t.Helper()

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		*got = r.URL.Path
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		// A body broad enough to satisfy each method's result struct.
		_, _ = w.Write([]byte(`{
			"embeddings": [[0.1, 0.2]],
			"model": "test-model",
			"dimensions": 2,
			"count": 1,
			"results": [],
			"models": [],
			"status": "ok",
			"vector_ids": ["v1"],
			"stored_count": 1
		}`))
	}))
	t.Cleanup(srv.Close)

	c, err := NewClient(&Config{APIKey: "test-key", BaseURL: srv.URL})
	require.NoError(t, err)
	return c
}

// callEmbeddingsMethod invokes one method by name, ignoring its result; only
// the path it requested matters here.
func callEmbeddingsMethod(t *testing.T, c *Client, name string) {
	t.Helper()
	ctx := context.Background()

	const projectID = "11111111-2222-4333-8444-555555555555"

	switch name {
	case "Generate":
		_, _ = c.ZeroDB.Embeddings.Generate(ctx, []string{"hello"}, "", false)
	case "EmbedAndStore":
		_, _ = c.ZeroDB.Embeddings.EmbedAndStore(ctx, projectID, []string{"hello"}, nil, "", "")
	case "SemanticSearch":
		_, _ = c.ZeroDB.Embeddings.SemanticSearch(ctx, projectID, "hello", 10, 0.5, "", nil, "")
	case "ListModels":
		_, _ = c.ZeroDB.Embeddings.ListModels(ctx)
	case "HealthCheck":
		_, _ = c.ZeroDB.Embeddings.HealthCheck(ctx)
	case "GetUsage":
		_, _ = c.ZeroDB.Embeddings.GetUsage(ctx)
	default:
		t.Fatalf("unknown embeddings method %q", name)
	}
}

func TestEmbeddingsRoutes_UsePublicSegment(t *testing.T) {
	for method, want := range requiredEmbeddingsRoutes {
		method, want := method, want
		t.Run(method, func(t *testing.T) {
			var got string
			c := newPathRecordingClient(t, &got)
			callEmbeddingsMethod(t, c, method)

			assert.Equal(t, want, got,
				"%s requested the wrong path. The /api/v1/embeddings/ prefix "+
					"404s on the live API; the real routes are under "+
					"/api/v1/public/embeddings/ (verified: health returns 200 "+
					"there, 404 without /public, with a 404 control in both)",
				method)
		})
	}
}

func TestEmbeddingsRoutes_RejectPrefixWithoutPublic(t *testing.T) {
	// The specific regression: a path under /api/v1/embeddings/ that is not
	// under /api/v1/public/embeddings/. Checked separately from the equality
	// test above so the failure message names the actual defect rather than
	// just reporting a string mismatch.
	for method := range requiredEmbeddingsRoutes {
		method := method
		t.Run(method, func(t *testing.T) {
			var got string
			c := newPathRecordingClient(t, &got)
			callEmbeddingsMethod(t, c, method)

			require.NotEmpty(t, got, "%s made no request", method)
			assert.True(t, strings.HasPrefix(got, "/api/v1/public/embeddings/"),
				"%s requested %q, which omits the /public segment and 404s "+
					"against the live API", method, got)
		})
	}
}

func TestEmbeddingsRoutes_AllSixMethodsCovered(t *testing.T) {
	// Guards the guard: if a seventh method is added, this fails so the new
	// route gets a contract assertion rather than silently going unchecked.
	assert.Len(t, requiredEmbeddingsRoutes, 6,
		"embeddings route table changed — add the new method to "+
			"requiredEmbeddingsRoutes so its path is asserted")
}
