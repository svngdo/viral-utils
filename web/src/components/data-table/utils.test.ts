import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { buildListParams, generatePageNumbers } from "./utils.ts";

describe("buildListParams", () => {
  it("serializes pagination, sorting, and search into query params", () => {
    assert.deepEqual(
      buildListParams({
        pagination: { pageIndex: 2, pageSize: 20 },
        sorting: [
          { id: "updatedAt", desc: true },
          { id: "name", desc: false },
        ],
        search: "douyin",
      }),
      {
        search: "douyin",
        sorting: "updatedAt desc,name",
        limit: 20,
        offset: 40,
      },
    );
  });
});

describe("generatePageNumbers", () => {
  it("returns empty array when totalPages <= 0", () => {
    assert.deepEqual(generatePageNumbers(0, 0), []);
    assert.deepEqual(generatePageNumbers(0, -1), []);
  });

  it("returns all pages without ellipses for small page counts", () => {
    assert.deepEqual(generatePageNumbers(0, 1), [0]);
    assert.deepEqual(generatePageNumbers(1, 3), [0, 1, 2]);
    assert.deepEqual(generatePageNumbers(2, 5), [0, 1, 2, 3, 4]);
  });

  it("inserts trailing ellipsis when near the start", () => {
    assert.deepEqual(generatePageNumbers(0, 10), [0, 1, "ellipsis-2", 9]);
    assert.deepEqual(generatePageNumbers(2, 10), [0, 1, 2, 3, "ellipsis-4", 9]);
  });

  it("inserts both ellipses when in the middle", () => {
    assert.deepEqual(generatePageNumbers(5, 10), [
      0,
      "ellipsis-1",
      4,
      5,
      6,
      "ellipsis-4",
      9,
    ]);
  });

  it("inserts leading ellipsis when near the end", () => {
    assert.deepEqual(generatePageNumbers(9, 10), [0, "ellipsis-1", 8, 9]);
    assert.deepEqual(generatePageNumbers(7, 10), [0, "ellipsis-1", 6, 7, 8, 9]);
  });
});
