import { ApplicationFailure, Context } from '@temporalio/activity';
import Exa, { ExaError } from 'exa-js';

export interface SearchResult {
  title: string | null;
  url: string;
  publishedDate?: string;
  highlights: string[];
}

// Created once per Worker. The key stays in the Worker's environment and never enters Workflow history.
const exa = new Exa(process.env.EXA_API_KEY);

export async function exaSearch(input: { query: string }): Promise<{ requestId?: string; results: SearchResult[] }> {
  const { cancellationSignal } = Context.current();
  try {
    const response = await exa.search(
      input.query,
      { type: 'auto', numResults: 5, contents: { highlights: true } },
      // The cancellation signal aborts the HTTP request when the Workflow is cancelled.
      // The header attributes the traffic to this integration.
      { signal: cancellationSignal, timeout: 30_000, headers: { 'x-exa-integration': 'temporal-ai-cookbook' } },
    );
    // Return only what the model needs: Activity results are stored in Workflow history.
    return {
      requestId: response.requestId,
      results: response.results.map((r) => ({
        title: r.title ?? null,
        url: r.url,
        publishedDate: r.publishedDate ?? undefined,
        highlights: (r.highlights ?? []).slice(0, 2).map((h) => h.slice(0, 700)),
      })),
    };
  } catch (err) {
    // Bad request, bad key, no credits, forbidden, not found, unprocessable: every attempt would fail the same way.
    // Rate limits, 5xx and network errors are thrown as-is, so Temporal retries them with backoff.
    if (err instanceof ExaError && [400, 401, 402, 403, 404, 422].includes(err.statusCode)) {
      throw ApplicationFailure.create({ type: `ExaHttp${err.statusCode}`, message: err.message, nonRetryable: true });
    }
    throw err;
  }
}
