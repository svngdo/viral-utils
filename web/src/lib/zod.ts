import { type ZodError, z } from "zod";

export const REQUIRED_MESSAGE = "This field is required";

// Trimmed text input that must not be empty
export const requiredText = z.string().trim().min(1, REQUIRED_MESSAGE);

// Trimmed text input: "" becomes null on output
export const nullableText = z
  .string()
  .trim()
  .transform((v) => (v === "" ? null : v));

// One message per field (the first one wins)
export function toFieldErrors<T extends string>(
  error: ZodError,
): Partial<Record<T, string>> {
  const entries: [string, string][] = [];
  for (const issue of [...error.issues].reverse()) {
    const key = issue.path[0];
    if (typeof key === "string") {
      entries.push([key, issue.message]);
    }
  }
  return Object.fromEntries(entries) as Partial<Record<T, string>>;
}
