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
  return Object.fromEntries(
    [...error.issues].reverse().map((i) => [i.path[0], i.message]),
  ) as Partial<Record<T, string>>;
}
