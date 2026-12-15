import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { z } from "zod";
import { nullableText, REQUIRED_MESSAGE, requiredText, toFieldErrors } from "./zod.ts";

describe("zod helpers", () => {
  it("requiredText trims and rejects blank strings", () => {
    assert.equal(requiredText.parse("  hello  "), "hello");
    const result = requiredText.safeParse("   ");
    assert.equal(result.success, false);
    if (!result.success) {
      assert.equal(result.error.issues[0]?.message, REQUIRED_MESSAGE);
    }
  });

  it("nullableText trims and converts blank strings to null", () => {
    assert.equal(nullableText.parse("  abc  "), "abc");
    assert.equal(nullableText.parse("   "), null);
    assert.equal(nullableText.parse(""), null);
  });

  it("toFieldErrors maps first error per field", () => {
    const schema = z.object({
      name: z.string().min(2, "Too short").max(1, "Impossible"),
      code: requiredText,
    });
    const parsed = schema.safeParse({ name: "", code: "  " });
    assert.equal(parsed.success, false);
    if (!parsed.success) {
      assert.deepEqual(toFieldErrors(parsed.error), {
        name: "Too short",
        code: REQUIRED_MESSAGE,
      });
    }
  });
});
