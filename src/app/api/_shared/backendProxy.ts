/**
 * Shared utilities for proxying requests to the Python backend.
 *
 * Previously every Next.js API route duplicated the same base-URL
 * resolution and fetch-forward-error pattern.  This module centralizes
 * that logic so routes only declare *what* to forward.
 */

import { NextRequest, NextResponse } from 'next/server';

/** Base URL of the Python backend, resolved once. */
export const BACKEND_BASE_URL =
  process.env.SERVER_BASE_URL || process.env.PYTHON_BACKEND_HOST || 'http://localhost:8001';

/**
 * Proxy a GET request to the backend and return the JSON response.
 *
 * @param path  - Backend path (e.g. `/auth/status`, `/models/config`).
 * @param opts  - Optional fetch options to merge into the request.
 */
export async function proxyGet(
  path: string,
  opts?: { headers?: Record<string, string>; cache?: RequestCache },
): Promise<NextResponse> {
  try {
    const response = await fetch(`${BACKEND_BASE_URL}${path}`, {
      method: 'GET',
      headers: {
        'Content-Type': 'application/json',
        ...opts?.headers,
      },
      cache: opts?.cache,
    });

    if (!response.ok) {
      const errorBody = await safeJsonOrText(response);
      return NextResponse.json(
        typeof errorBody === 'string' ? { error: errorBody } : errorBody,
        { status: response.status },
      );
    }

    const data = await response.json();
    return NextResponse.json(data);
  } catch (error: unknown) {
    return internalError(error);
  }
}

/**
 * Proxy a POST request to the backend and return the JSON response.
 *
 * @param request - The incoming Next.js request (body is forwarded as-is).
 * @param path    - Backend path (e.g. `/auth/validate`).
 */
export async function proxyPost(
  request: NextRequest,
  path: string,
): Promise<NextResponse> {
  try {
    const body = await request.json();

    const response = await fetch(`${BACKEND_BASE_URL}${path}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });

    if (!response.ok) {
      const errorBody = await safeJsonOrText(response);
      return NextResponse.json(
        typeof errorBody === 'string' ? { error: errorBody } : errorBody,
        { status: response.status },
      );
    }

    const data = await response.json();
    return NextResponse.json(data);
  } catch (error: unknown) {
    return internalError(error);
  }
}

/**
 * Standard CORS preflight response reusable by any API route.
 *
 * @param methods - Allowed HTTP methods (defaults to `"GET, POST, OPTIONS"`).
 */
export function corsOptions(methods = 'GET, POST, OPTIONS'): NextResponse {
  return new NextResponse(null, {
    status: 204,
    headers: {
      'Access-Control-Allow-Origin': '*',
      'Access-Control-Allow-Methods': methods,
      'Access-Control-Allow-Headers': 'Content-Type, Authorization',
    },
  });
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

async function safeJsonOrText(response: Response): Promise<unknown> {
  try {
    return await response.json();
  } catch {
    return await response.text();
  }
}

function internalError(error: unknown): NextResponse {
  console.error('Error forwarding request to backend:', error);
  const message = error instanceof Error ? error.message : 'An unknown error occurred';
  return NextResponse.json({ error: message }, { status: 500 });
}
