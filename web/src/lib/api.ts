type QueryValue = string | number | boolean | undefined;

export function buildListParams({
  pagination,
  sorting,
  search,
}: {
  pagination: { pageIndex: number; pageSize: number };
  sorting: { id: string; desc: boolean }[];
  search: string;
}): Record<string, QueryValue> {
  return {
    search,
    sorting: sorting.map(({ id, desc }) => `${id}${desc ? " desc" : ""}`).join(","),
    limit: pagination.pageSize,
    offset: pagination.pageIndex * pagination.pageSize,
  };
}

interface ApiOptions extends RequestInit {
  params?: Record<string, QueryValue>;
}

type ErrorBody = {
  error?: {
    code?: string;
    message?: string;
    fields?: Record<string, string>;
  };
};

export class ApiError extends Error {
  readonly status: number;
  readonly code?: string;
  readonly fields?: Record<string, string>;

  constructor(
    message: string,
    options: {
      status: number;
      code?: string;
      fields?: Record<string, string>;
    },
  ) {
    super(message);
    this.name = "ApiError";
    this.status = options.status;
    this.code = options.code;
    this.fields = options.fields;
  }
}

const baseUrl = import.meta.env.VITE_API_URL;

function getErrorMessage(result: ErrorBody | null, status: number): string {
  if (typeof result?.error?.message === "string") {
    return result.error.message;
  }
  return `Request failed (${status})`;
}

function getErrorFields(result: ErrorBody | null): Record<string, string> | undefined {
  const fields = result?.error?.fields;
  if (!fields || typeof fields !== "object" || Array.isArray(fields)) {
    return undefined;
  }
  return Object.values(fields).every((value) => typeof value === "string")
    ? fields
    : undefined;
}

export async function api<T>(path: string, options: ApiOptions = {}): Promise<T> {
  if (!baseUrl?.trim()) {
    throw new Error("Set VITE_API_URL in web/.env before making API requests");
  }

  const { params, ...requestOptions } = options;

  const url = new URL(`${baseUrl.replace(/\/+$/, "")}/${path.replace(/^\/+/, "")}`);
  for (const [key, value] of Object.entries(params ?? {})) {
    if (value !== undefined) {
      url.searchParams.set(key, String(value));
    }
  }

  const headers = new Headers(requestOptions.headers);
  if (requestOptions.body && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  const response = await fetch(url, { ...requestOptions, headers });

  if (response.status === 204) {
    return undefined as T;
  }

  const result = await response.json().catch(() => null);

  if (!response.ok) {
    throw new ApiError(getErrorMessage(result, response.status), {
      status: response.status,
      code: typeof result?.error?.code === "string" ? result.error.code : undefined,
      fields: getErrorFields(result),
    });
  }

  return result as T;
}
