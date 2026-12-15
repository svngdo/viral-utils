import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { formatDate, timeAgo } from "./formatters.ts";

describe("timeAgo", () => {
  it("returns '-' for nullish or invalid values", () => {
    assert.equal(timeAgo(null), "-");
    assert.equal(timeAgo(undefined), "-");
    assert.equal(timeAgo(""), "-");
    assert.equal(timeAgo("not-a-date"), "-");
  });

  it("returns 'just now' for timestamps within a minute", () => {
    assert.equal(timeAgo(new Date(Date.now() - 10_000)), "just now");
  });

  it("formats past minutes, hours, and days", () => {
    assert.equal(timeAgo(new Date(Date.now() - 5 * 60_000)), "5 minutes ago");
    assert.equal(timeAgo(new Date(Date.now() - 2 * 3_600_000)), "2 hours ago");
    assert.equal(timeAgo(new Date(Date.now() - 24 * 3_600_000)), "yesterday");
  });
});

describe("formatDate", () => {
  it("returns '-' for invalid dates", () => {
    assert.equal(formatDate("invalid"), "-");
  });

  it("formats a Date as YYYY-MM-DD", () => {
    assert.equal(formatDate(new Date(2026, 0, 5)), "2026-01-05");
    assert.equal(formatDate(new Date(2026, 11, 15)), "2026-12-15");
  });
});
