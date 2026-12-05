# Code Review Report — Viral Utils (`v1`)

**Scope:** Full read-only review of `api/` (FastAPI + SQLAlchemy Core + Alembic + SQLite) and `web/` (React 19 + TypeScript + Vite + Tailwind CSS + TanStack Query + Zod), calibrated for a **growing app** adding new features (e.g. `videos`) with clean, scalable patterns and minimal over-engineering.

---

## Automated Check Results

| Check | Command | Result | Notes |
| --- | --- | --- | --- |
| Backend lint & format | `uv run ruff check . && uv run ruff format --check .` | Pass | 0 issues across 29 files |
| Backend tests | `uv run pytest -v` | Pass (13/13) | 1 `StarletteDeprecationWarning` (`httpx` vs `httpx2`); narrow coverage |
| Frontend typecheck | `bun run tsc -b --noEmit` | Pass | 0 errors |
| Frontend lint | `bun run lint` (`biome check .`) | 1 warning, 1 info | `noNonNullAssertion` in `web/src/main.tsx:6`; Biome schema `2.6.9` vs CLI `2.6.10` |

---

## What's Working Well

Before diving into issues, several solid patterns are already in place and worth keeping:

- **Feature-based folder structure** on both backend (`api/src/systems/`, `api/src/sources/`) and frontend (`web/src/features/systems/`, `web/src/features/sources/`). Adding `videos/` fits naturally.
- **Clean custom `data-table/` separation** (`types.ts`, `useTableState.ts`, `DataTable.tsx`, `DataTablePagination.tsx`) without over-abstracting.
- **Vietnamese text normalization (`normalize_text`)** with dedicated `name_sort` / `description_sort` keys and automated regression tests for `Đ`/`đ`.
- **SQLite foreign keys enabled** at connection time in `api/src/core/database.py` and proper `lifespan` engine disposal in `api/src/main.py`.
- **Strict Pydantic input validation** (`extra="forbid"`) and clean domain exception hierarchy (`ConflictError`, `NotFoundError`).

---

## 1. Bugs & Logic Issues (Fix First)

### 1.1 Editing a Source Silently Wipes `url` to `NULL` (Data Loss)
- **Where:** `web/src/features/sources/components/EditSourceDialog.tsx:17-26`, `web/src/features/sources/schemas.ts:43-63`, `api/src/sources/repository.py:216-249`
- **Issue:** `SourceFormDialog` and `sourceFormSchema` do not include `url`. When editing an existing source, the payload omits `url`. On the backend, `PATCH /sources/{source_id}` uses `SourceRequest` where `url: str | None = None`, and `update_source` unconditionally executes `SET ... url = :url ...`.
- **Why it's an issue:** Every time a user edits any field on a source (e.g., `note` or `niche`), any existing `url` stored in the DB is silently overwritten with `NULL` — even though `url` is displayed in the Sources table.
- **Fix suggestion:**
  1. Decide whether `url` is user-editable (add it to `SourceFormDialog`, `sourceFormSchema`, `EditSourceDialog`, `DEFAULT_SOURCE_FORM_DATA`) or server-derived.
  2. On the backend, align HTTP method with semantics: either change full-replacement endpoints from `PATCH` to `PUT`, or make `PATCH` a true partial update using `SourcePatchRequest` + `data.model_fields_set` so omitted fields are never overwritten.

### 1.2 Out-of-the-Box CORS Mismatch Blocks Local Frontend
- **Where:** `web/.env.example:1` (`PORT=3001`) vs `api/src/main.py:24-27` (`allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"]`)
- **Issue:** Following `README.md` (`cp .env.example .env`) starts Vite on port `3001`, while the API only permits port `3000`.
- **Why it's an issue:** Fresh clones and other developers hit immediate CORS failures on every API call.
- **Fix suggestion:** Move `cors_origins` into `Settings` (`api/src/core/config.py`) with a sensible dev default (e.g. `["http://localhost:3000", "http://127.0.0.1:3000", "http://localhost:3001", "http://127.0.0.1:3001"]`) and document it in `api/.env.example`.

### 1.3 Stale `sources.search_text` When a System Is Renamed
- **Where:** `api/src/systems/repository.py:181-224`, `api/src/sources/repository.py:31-57`
- **Issue:** `sources.search_text` denormalizes `systems.name` at source creation/update time, but `update_system` never refreshes `sources.search_text` for sources linked to that system.
- **Why it's an issue:** After renaming system `"Alpha"` to `"Beta"`, searching Sources for `"Beta"` misses those sources, while searching for `"Alpha"` still returns them.
- **Fix suggestion:** Inside `update_system` (same transaction), if `name` changed, rebuild `search_text` for all rows in `sources WHERE system_id = :id` — or stop embedding `system_name` in `sources.search_text` and search `WHERE sources.search_text LIKE :search OR systems.name_sort LIKE :search` (since `list_sources` already `LEFT JOIN`s `systems`; just add the same `LEFT JOIN` to `get_source_count`). The `LEFT JOIN` approach completely eliminates cross-table denormalization drift.

### 1.4 Frontend Cache Goes Stale Across Systems -> Sources
- **Where:** `web/src/features/systems/hooks.ts:18-21, 49-65`
- **Issue:** `useUpdateSystem` and `useDeleteSystems` only invalidate `["systems"]` and never invalidate `["sources"]`.
- **Why it's an issue:** Because `sources` display `systemName` and cascade-delete when a system is deleted, switching to the Sources tab after editing/deleting a system shows stale system names or deleted rows until a manual refresh or refetch.
- **Fix suggestion:** Invalidate `["sources"]` (in addition to `["systems"]`) inside `useUpdateSystem` and `useDeleteSystems` (ideally via a shared `queryKeys` object so cross-feature keys stay typed and centralized).

### 1.5 Silent Cascading Deletes Without User Warning
- **Where:** `api/alembic/versions/695a0dc27862_create_sources_table.py:40-43`, `web/src/features/systems/components/DeleteSystemsDialog.tsx:42-43`
- **Issue:** `sources.system_id` is nullable (`TEXT`), yet its foreign key is `ON DELETE CASCADE`. Deleting a system silently deletes **all sources** assigned to it (and all `videos` under those sources). Meanwhile `DeleteSystemsDialog` only shows `"Do you want to delete <uuid>"`.
- **Why it's an issue:** Accidental data loss — since a source can legitimately exist with `system_id = NULL` ("No system"), users reasonably expect deleting a system to unassign sources (or block deletion), not wipe all their sources and videos.
- **Fix suggestion:** Decide the intended domain behavior:
  - If sources should survive system deletion: migrate FK to `ON DELETE SET NULL` (recommended since `system_id` is already nullable).
  - If cascade deletion is truly intended: explicitly warn in `DeleteSystemsDialog` (e.g. "This will also permanently delete all sources and videos in this system") and show item names/counts rather than raw UUIDs.

### 1.6 Search Does Not Reset `pageIndex`, Causing Empty-Page Trap
- **Where:** `web/src/components/data-table/useTable.ts:207-210`, `web/src/features/systems/SystemsPage.tsx:58-60`, `web/src/features/sources/SourcesPage.tsx:58-60`
- **Issue:** `setSearch` updates `search` without resetting `pagination.pageIndex` to `0` (or clearing `rowSelection`).
- **Why it's an issue:** If a user is on page 4 (`offset=30`) and types a search matching 2 items, the table requests `offset=30` and displays `"No results."` while pagination says `"31-2 of 2"`.
- **Fix suggestion:** Wrap `setSearch` in `useTable` (or `useTableState`) so changing search resets `pageIndex` to `0` and clears `rowSelection` (matching what `toggleSorting` and `setPageSize` already do).

### 1.7 Row Selection & Page Index Not Cleared After Bulk Delete
- **Where:** `web/src/features/systems/SystemsPage.tsx:61-62, 76`, `web/src/features/sources/SourcesPage.tsx:61-62, 77`
- **Issue:** After deleting rows via `DeleteSystemsDialog` / `DeleteSourcesDialog`, `table.clearRowSelection()` is never called, and if the user deleted every row on the last page, `pageIndex` remains out of bounds (`pageIndex >= totalPages`).
- **Why it's an issue:** Stale deleted IDs linger in `rowSelection` (if the user navigates or deletes again), and deleting the last item on page 3 leaves them staring at an empty page 3.
- **Fix suggestion:** Pass an `onDeleted` callback (or clear selection on delete success) to `clearRowSelection()`, and clamp `pageIndex` when `totalPages > 0 && pageIndex >= totalPages`.

### 1.8 `Textarea` Silently Drops the `error` Prop
- **Where:** `web/src/components/ui/Textarea.tsx:9, 19-26`
- **Issue:** `Textarea` accepts and destructures `error?: string`, but never styles the border red or renders an error message (unlike `Input.tsx`).
- **Why it's an issue:** Any validation error on `description` or `note` will silently fail to display to the user, making forms appear broken when submission is blocked.
- **Fix suggestion:** Mirror `Input.tsx`'s error border styling and `<p id={`${textareaId}-error`}>` rendering (plus `aria-invalid` / `aria-describedby`), or extract shared field wrapper markup (`FormField`).

### 1.9 `api/src/core/exceptions.py` Swallows All 500 Tracebacks Without Logging
- **Where:** `api/src/core/exceptions.py:58-63`
- **Issue:** The global `@app.exception_handler(Exception)` catches every unhandled exception and returns `{"detail": "INTERNAL SERVER ERROR"}` without logging `exc`.
- **Why it's an issue:** In Starlette/FastAPI, a custom `Exception` handler suppresses the default traceback logging. Unexpected production or dev bugs become invisible in server logs.
- **Fix suggestion:** Add `logger = logging.getLogger(__name__)` and call `logger.exception("Unhandled exception on %s %s", request.method, request.url.path)` before returning the 500 `JSONResponse`.

### 1.10 Broad `IntegrityError` Catch Misattributes Errors
- **Where:** `api/src/sources/router.py:51-52, 78-79`, `api/src/systems/router.py:59-60, 86-87`
- **Issue:** Every `sqlalchemy.exc.IntegrityError` is converted into `SourceExternalIdExistsError` or `SystemNameExistsError`.
- **Why it's an issue:** `IntegrityError` also fires for `FOREIGN KEY`, `CHECK`, and `NOT NULL` violations. Reporting `"A source with this external id already exists"` when a `system_id` FK fails (race condition) or a `CHECK` fails is misleading and hard to debug. Additionally, `sources` uniqueness is on `(platform, external_id)`, not `external_id` alone.
- **Fix suggestion:** Inspect the underlying error/constraint (or SQLite error message such as `"UNIQUE constraint failed: sources.platform, sources.external_id"`) before mapping to `ConflictError`, and re-raise unexpected `IntegrityError`s so they are logged as 500s. Update the message to `"A source with this platform and external ID already exists"`.

### 1.11 `last_fetched` / `published_at` Schema Type Mismatch (DB vs Code vs Script)
- **Where:** `api/alembic/versions/695a0dc27862_create_sources_table.py:35`, `api/alembic/versions/069e111cfd1c_create_videos_table.py:33`, `api/src/sources/schemas.py:29`, `api/scripts/transfer_data.py:222`
- **Issue:** The `sources` migration declares `last_fetched INTEGER` (and `videos` declares `published_at INTEGER`), while `created_at`/`updated_at` are `TEXT NOT NULL` ISO-8601 strings, Pydantic declares `last_fetched: datetime | None`, and `transfer_data.py` inserts an ISO string (`unix_to_iso(...)`).
- **Why it's an issue:** SQLite's dynamic typing hides the mismatch today, but sorting/comparing mixed integer timestamps and ISO strings breaks ordering, and migrating to PostgreSQL later would fail immediately.
- **Fix suggestion:** Standardize on one timestamp format across all tables (`TEXT` UTC ISO-8601 strings, matching `created_at`/`updated_at`) via a new Alembic migration before `videos` goes live.

### 1.12 Bugs in `api/scripts/transfer_data.py`
- **Where:** `api/scripts/transfer_data.py:7-8, 197, 210, 222, 233`
- **Issue:**
  1. Line 197 generates `"id": str(uuid.uuid4())`, while line 210 calls `uuid.uuid4()` a **second time** inside `search_text` — so the source's ID is never actually searchable.
  2. Line 222 calls `unix_to_iso(row["last_fetched"])` without checking for `None` (crashes with `TypeError` on unfetched sources).
  3. Line 233 logs `len(rows)` instead of the filtered count actually inserted.
  4. Lines 7-8 hardcode personal paths (`/Users/sang/Desktop/viral-utils/v0.db`, `v1.db`).
- **Why it's an issue:** Re-running the migration script produces corrupted `search_text`, crashes on `NULL` `last_fetched`, and fails on any other machine.
- **Fix suggestion:** Generate `source_id = str(uuid.uuid4())` once per row, guard `unix_to_iso` for `None`, accept `--old-db` / `--new-db` CLI args (via `argparse`), or archive/remove the one-off v0->v1 migration script once migration is complete.

### 1.13 Minor UI / Runtime Bugs
- **`web/src/features/systems/SystemsPage.tsx:65-69`:** Missing `isLoading={isPending}` on `<DataTable>` (unlike `SourcesPage.tsx:68`), causing a `"No results."` flash while loading.
- **`web/src/components/data-table/DataTablePagination.tsx:52-58`:** Page number `<Button>`s ignore the `disabled` prop (only Prev, Next, and `<select>` use it), and neither page passes `disabled={isPlaceholderData}` / `disabled={isFetching}`.
- **`web/src/components/data-table/DataTablePagination.tsx:61`:** `key={`ellipsis-${pageIndex}`}` where `pageIndex` is already `"ellipsis-1"`, generating `"ellipsis-ellipsis-1"`. Just use `key={pageIndex}`.
- **`web/src/components/ui/Input.tsx:20-29` & `Textarea.tsx:20-25`:** `{...props}` is spread before `className`, silently discarding any `className` passed by callers. Destructure `className` and merge it.
- **`web/src/components/ui/Input.tsx:11` & `Textarea.tsx:11`:** `id ?? props.name ?? generatedId` can create duplicate DOM `id`s if two components use the same `name`. Prefer `id ?? generatedId`.
- **`api/src/sources/repository.py:103` & `api/src/systems/repository.py:57`:** `WHERE search_text LIKE :search` with `search=""` evaluates `NULL LIKE '%%'` as false — any row with `search_text IS NULL` (allowed by the schema) would vanish from list/count queries. Skip the `WHERE` clause when `normalized_search == ""` (also avoids an unnecessary `LIKE` scan on unfiltered lists).
- **`api/src/core/exceptions.py:5-22`:** Custom exceptions set `self.message` without calling `super().__init__(self.message)`, so `str(exc)` returns `""` in logs/tracebacks/tests. Call `super().__init__(message)` in the base classes (`ConflictError`, `NotFoundError`, etc.) and `super().__init__(...)` in subclasses.
- **`api/src/sources/schemas.py:37`:** `SourceRequest.external_id: str` lacks `StringConstraints(strip_whitespace=True, min_length=1)` (unlike `SystemName`), so the API accepts `""` or `"   "` as an `externalId`.

---

## 2. Naming Conventions (Folders, Files, Variables, Types)

| Location | Current Name | Problem | Suggested Fix |
| --- | --- | --- | --- |
| `web/src/features/systems/hooks.ts:18` | `useInvalidateSources` | Copy-paste error inside the `systems` feature! | Rename to `useInvalidateSystems` |
| `web/src/components/data-table/useTable.ts:8` | `useTable` | Calls **zero** React hooks; violates React's `use*` hook naming rule (can confuse React Compiler & linters) | Rename to `createTable` / `buildTable`, OR fold `useTableState` into `useTable` so it is a real hook |
| `web/src/lib/formatters.ts:51` | `formatDateTime` | Returns only `YYYY-MM-DD` (no time component) | Rename to `formatDate` (or format both date and time) |
| `web/src/components/data-table/DataTableToolbar.tsx:6` | `searchPlaceHolder` | Wrong camelCase capitalization (`H`) | Rename to `searchPlaceholder` |
| `web/src/features/systems/api.ts:6` vs `sources/api.ts:6` | `getSystems` vs `fetchSources` | Inconsistent verb for list endpoints | Pick one convention across all features (e.g., `listSystems` / `listSources` or `getSystems` / `getSources`) |
| `web/src/features/systems/columns.tsx:6` vs `sources/columns.tsx:7` | `SystemsMeta` vs `SourceMeta` | Plural vs singular for the same concept | Standardize on `SystemsTableMeta` / `SourcesTableMeta` (or `SystemTableMeta` / `SourceTableMeta`) |
| `api/src/sources/router.py:88` & `systems/router.py:96` | `delete_source` / `delete_system` | Singular handler name for a bulk delete endpoint (`body: BulkDeleteRequest`); repos use plural `delete_sources` / `delete_systems` | Rename handlers to `delete_sources` / `delete_systems` |
| `api/src/systems/repository.py:20` vs `sources/repository.py:31` | `build_system_search_text` vs `_build_source_search_text` | One is public (no underscore, no return type), the other is private (`_`, typed) | Prefix with `_` and add `-> str` return type |
| `web/src/features/*/constants.ts` | `DEFAULT_SYSTEM_FORM_DATA` / `DEFAULT_SOURCE_FORM_DATA` | Typed as `*FormValues` (input), NOT `*FormData` (parsed output) | Rename to `DEFAULT_SYSTEM_FORM_VALUES` / `DEFAULT_SOURCE_FORM_VALUES` |
| `web/src/features/*/hooks.ts` | `QUERY_KEYS = ["systems"]` | Plural name for a single key; `useSystemOptions` doesn't reuse it (`["systems", "options"]`) | Use a query-key factory: `systemKeys = { all: ["systems"] as const, list: (...) => [...], options: () => ["systems", "options"] as const }` |
| `web/src/features/*/components/*Dialog.tsx` | `CreateDialogProps`, `EditDialogProps`, `DeleteDialogProps` vs `SystemFormDialogProps` | Inconsistent prefixing and inline vs named prop types | Standardize on named `type <ComponentName>Props = { ... }` for all components |
| `web/src/components/data-table/useTable.ts` & `DataTablePagination.tsx` | `<T, M>` vs `<TData, TMeta>` in `DataTable.tsx` & `types.ts` | Inconsistent generic parameter names within the same module | Use `<TData, TMeta = unknown>` consistently across `data-table/` |
| `web/src/features/systems/columns.tsx` vs `sources/columns.tsx` | `"Created at"`, `"Updated at"` vs `"Translated Name"`, `"Url"` | Mix of sentence case, Title Case, and `"Url"` instead of `"URL"` | Pick one header casing style (e.g. Title Case + `"URL"`) |
| `web/src/features/*/components/*Toolbar.tsx` | `Delete ${selectedCount} items` | Renders `"Delete 1 items"` | Use `Delete ${selectedCount} ${selectedCount === 1 ? "item" : "items"}` |
| `api/src/` packages | `__init__.py` in `src/` and `src/utils/`, missing in `core/`, `sources/`, `systems/` | Mix of regular packages and implicit namespace packages | Add empty `__init__.py` to `core/`, `sources/`, `systems/` (and `tests/`) for explicitness |

---

## 3. Coding Conventions, Consistency & Tooling Hygiene

### 3.1 Broken / Unused Frontend Response Schemas & Wire-Format Inconsistency
- **Where:** `web/src/features/systems/schemas.ts:3-15`, `web/src/features/sources/schemas.ts:7-63`
- **Issue:**
  1. `systemSchema` and `sourceSchema` define snake_case fields (`created_at`, `system_id`, `external_id`) with `.transform()` to camelCase, **but are never invoked at runtime** — they are only used via `z.output<typeof ...>` to derive TypeScript types! Because the backend returns **camelCase** (`BaseSchema` with `alias_generator=to_camel`), calling `.parse()` on an actual API response would fail.
  2. `sourceFormSchema` transforms outgoing payloads to **snake_case** (`system_id`, `external_id`), while `systemFormSchema` keeps camelCase/matching keys. This only works because backend `BaseSchema` sets `populate_by_name=True`.
- **Why it's an issue:** Future contributors will read `schemas.ts`, assume the API uses snake_case, and write broken runtime parsers or mismatched payloads for `videos`.
- **Fix suggestion:**
  - Pick **camelCase** end-to-end on the HTTP JSON wire (since FastAPI `BaseSchema` already serializes camelCase!).
  - Remove the `.transform()` snake_case conversions from `sourceSchema`, `systemSchema`, and `sourceFormSchema`.
  - If you don't intend to validate responses at runtime, use plain `export type Source = { ... }` / `export type System = { ... }` (simpler and honest), OR actually call `schema.parse(result)` inside `api.ts`.

### 3.2 Dead & Commented-Out Code
- **`web/src/components/data-table/DataTableToolbar.tsx`:** Exported from `data-table/index.ts`, never imported anywhere (replaced by `SystemsToolbar` + `SourcesToolbar`). Either adopt it or delete it.
- **`web/src/components/data-table/utils.ts:38-73`:** 36 lines of commented-out old `generatePageNumbers` implementation. Delete (git history preserves it).
- **`web/src/features/systems/constants.ts:8-10` & `sources/constants.ts:23-25`:** `DEFAULT_SYSTEM_FORM_ERRORS` and `DEFAULT_SOURCE_FORM_ERRORS` are exported and never used.
- **`web/src/features/systems/columns.tsx:7` & `sources/columns.tsx:8`:** `onEdit` is declared in `SystemsMeta`/`SourceMeta` and passed from both pages, yet never called in `columns.tsx` (edit happens via `onRowDoubleClick`). Either add an Edit action button or remove `onEdit` from `meta`.
- **`api/src/core/constants.py`:** Entire file is unused and hardcodes `~/Desktop/viral-utils`. Move these to `Settings` when filesystem features are implemented, or remove until needed.
- **`api/src/sources/router.py:53-54` & `systems/router.py:61-62`:** `except Exception: raise` is a no-op. Remove it.
- **`web/src/components/data-table/DataTableHeader.tsx:17`:** Redundant `key={column.id}` on `<th>` (key is already provided on `<DataTableHeader key={column.id} />`).
- **`web/src/components/ui/Input.tsx:41`:** `Input.displayName = "Input"` is unnecessary for a React 19 function component (leftover from `forwardRef`).
- **`web/src/components/ui/ErrorText.tsx:4`:** `message: string` is required in `ErrorTextProps` yet has a default `= ""`.

### 3.3 Tooling & Config Hygiene
- **`@biomejs/biome` missing from `web/package.json` `devDependencies`:** `"lint": "biome check ."` relies on a globally installed binary, which causes version drift (already showing `schema 2.6.9` vs `CLI 2.6.10`) and fails on machines without global Biome. Add `@biomejs/biome` to `devDependencies` and run `bunx biome migrate`.
- **`web/biome.json:29-30` disables `noUnusedVariables` and `noUnusedFunctionParameters`:** That's why unused `error` in `Textarea.tsx` went unnoticed (`tsc`'s `noUnusedParameters` ignores destructured props when `...rest` is present). Re-enable both rules.
- **`web/src/main.tsx:6`:** Fix the single Biome warning (`document.getElementById("root")!`) with an explicit null check:
  ```ts
  const root = document.getElementById("root");
  if (!root) throw new Error("Root element #root not found");
  createRoot(root).render(...);
  ```
- **`web/tsconfig.json:9-11`:** `"strict": true` is placed in the solution `tsconfig.json` (which has `"files": []`), where it does NOT apply to `tsconfig.app.json` or `tsconfig.node.json`. It currently works only because TypeScript 6 defaults `strict` to `true`. Move `"strict": true` explicitly into `tsconfig.app.json` and `tsconfig.node.json` and remove `compilerOptions` from `web/tsconfig.json`.
- **`api/pyproject.toml`:**
  - `pydantic-settings` is imported directly in `api/src/core/config.py` but missing from `dependencies` (currently works only as a transitive dependency of `fastapi[standard]`). Add `"pydantic-settings"` explicitly.
  - Replace placeholder `description = "Add your description here"`.
- **`api/ruff.toml:23`:** Stale comment `# allow intentional non-ASCII symbols in translation prompts` (no translation prompts exist). Also consider adding `"N"` (pep8-naming) and `"DTZ"` (timezone-aware datetimes) rules.
- **`web/README.md`:** Still the default Vite + ESLint starter template even though the project uses Biome and Bun. Replace with brief project-specific notes or remove in favor of root `README.md`.

### 3.4 Small Code Style Inconsistencies
- **Falsy values in `className` arrays:** `DataTable.tsx:54-57, 63-66` and `Page.tsx:11, 38` do `[..., cond && "cls"].join(" ")`, emitting literal `"false"` or `"undefined"` in DOM `class` attributes. Add a tiny `cn(...inputs: (string | false | null | undefined)[]) => inputs.filter(Boolean).join(" ")` helper in `web/src/lib/cn.ts`.
- **Global button hover style (`web/src/index.css:8-10`):** `button:hover:not(:disabled) { @apply bg-gray-100; }` affects every `<button>` app-wide (including table sort headers and future icon buttons). Keep hover backgrounds scoped to component classes (`Button`, sort header, etc.) rather than a global base rule.
- **Array type syntax:** `Array<string>` in `systems/api.ts:51`, `DeleteSystemsDialog.tsx:14`, `DeleteSourcesDialog.tsx:14` vs `string[]` everywhere else. Standardize on `string[]`.
- **`type` vs `interface`:** `web/src/lib/api.ts:3` and `DataTableToolbar.tsx:3` use `interface`; the rest of the codebase uses `type`. Standardize on `type` (or document the split).
- **React namespace vs type imports:** Some files use `React.SubmitEvent` / `React.SyntheticEvent` / `React.ReactNode` globally while importing `type { ChangeEvent, ReactNode } from "react"`. Use explicit `import type { ... } from "react"` consistently.
- **FastAPI parameter annotations:** `api/src/sources/router.py` and `systems/router.py` use `Annotated[UUID, Path()]` on `GET /{id}` but plain `UUID` on `PATCH /{id}`, and `Annotated[str, Query()]` on `sorting` but plain `str` on `search`. Pick one consistent style (plain types when no constraints/metadata are needed, `Annotated[..., Query(...)]` when constraints exist).
- **`formatters.ts` performance:** `timeAgo()` allocates `units` and `new Intl.RelativeTimeFormat("en", { numeric: "auto" })` on every cell render. Hoist both to module-level constants.
- **`lib/zod.ts:15-21`:** `toFieldErrors` does `i.path[0]` without checking `i.path.length > 0`, which would map root-level errors to key `"undefined"`. Guard with `if (typeof key === "string")`.
- **Form error clearing UX (`SystemFormDialog.tsx:49`, `SourceFormDialog.tsx:53`):** Editing one field runs `setFormErrors({})`, wiping errors on all other invalid fields. Clear only the changed field (`setFormErrors((prev) => ({ ...prev, [name]: undefined }))`).

---

## 4. Architecture, Duplication & Scalability (Preparing for `videos` & Beyond)

Right now you have 2 resources (`systems`, `sources`) and are already preparing `videos`. Fixing these structural patterns *now* will cut boilerplate in half for every new feature without over-engineering.

### 4.1 Frontend: Eliminate Copy-Paste Between Features
1. **Unify `SystemsToolbar` + `SourcesToolbar` + unused `DataTableToolbar`:**
   - `SystemsToolbar.tsx` and `SourcesToolbar.tsx` are **100% identical**! Meanwhile `DataTableToolbar.tsx` sits unused.
   - **Fix:** Replace both with a single `DataTableToolbar` (fixing `searchPlaceholder`, reusing `SearchInput`, accepting `actions` or `selectedCount` + `onDeleteSelected`, and supporting `isUpdating`).
2. **Extract a reusable `ConfirmDeleteDialog`:**
   - `DeleteSystemsDialog.tsx` and `DeleteSourcesDialog.tsx` are ~98% identical.
   - **Fix:** Create `web/src/components/ui/ConfirmDeleteDialog.tsx` taking `title`, `description` / `itemCount`, `isPending`, `error`, `onConfirm`, `onClose`. Show human-readable counts/names (and cascade warnings where relevant) instead of raw UUIDs.
3. **Extract a reusable `Select` UI component:**
   - `SystemSelect.tsx` and `PlatformSelect.tsx` duplicate the exact same `<label> + <select> + error` markup and Tailwind classes.
   - **Fix:** Add `web/src/components/ui/Select.tsx` mirroring `Input.tsx`. `SystemSelect` and `PlatformSelect` become ~15-line wrappers around `Select`.
4. **Extract a generic `useCrudDialogs<T>()` hook:**
   - `useSystemDialogs` and `useSourceDialogs` are identical state machines (`create | edit | delete | null`).
   - **Fix:** Create `web/src/hooks/useCrudDialogs.ts` so `systems`, `sources`, `videos`, etc. reuse it directly.
5. **Extract list query-param serialization:**
   - Both `systems/api.ts` and `sources/api.ts` repeat:
     ```ts
     sorting: sorting.map(({ id, desc }) => `${id}${desc ? " desc" : ""}`).join(","),
     limit: pagination.pageSize,
     offset: pagination.pageIndex * pagination.pageSize,
     ```
   - **Fix:** Add a shared `toListQueryParams({ pagination, sorting, search })` helper in `web/src/lib/api.ts`.
6. **Upgrade `web/src/lib/api.ts` for scale:**
   - Introduce an `ApiError extends Error` with `status: number` and `detail?: unknown` so callers can handle 404/409/422 cleanly.
   - Support `signal` forwarding from TanStack Query (`queryFn: ({ signal }) => getSystems(..., signal)`) so stale in-flight search/pagination requests are cancelled.
   - Configure `QueryClient` defaults in `App.tsx` (e.g., `staleTime: 30_000` and skip retries on 4xx `ApiError`s so 404/422 errors fail fast instead of retrying 3 times).
   - Add a root `ErrorBoundary` and a 404 catch-all route in `web/src/routes.ts`.
7. **Fix `createSelectColumn` & header indeterminate state:**
   - `createSelectColumn.tsx` hardcodes `row.id` (instead of `table.getRowId(row, index)`) and doesn't wire `table.isSomePageRowsSelected` to the header checkbox's `indeterminate` property (even though `useTable` already computes it!).
   - Also check `Dialog.tsx`: the comment on `SourceFormDialog.tsx:80` says "`isBusy` prevents closing via Esc or backdrop while saving", but `Dialog.tsx` has no backdrop click handler at all. Either implement backdrop click (`e.target === ref.current`) or fix the comment.

### 4.2 Backend: Clean, Scalable Patterns Without Heavy Abstractions
1. **Use explicit per-entity sort column allowlists & shared `build_order_by`:**
   - Currently `parse_sorting(sorting, Source)` inspects `Source.model_fields` (allowing clients to sort by internal fields like `searchText`, and crashing with 500 if a joined/computed field isn't in `_SORT_COLUMN_MAP`), and both repositories duplicate `order_clauses` string building.
   - **Fix:** Define an explicit `SORTABLE_COLUMNS: dict[str, str]` per repository (mapping API camelCase key -> SQL column expression) and move `parse_sorting` + `build_order_by` into `api/src/core/sorting.py`.
2. **Don't expose `search_text` in API responses:**
   - `Source.search_text` and `System.search_text` return an internal denormalized search blob on every row of every list/detail response.
   - **Fix:** Remove `search_text` from `Source` and `System` Pydantic response schemas and from `SELECT` / `RETURNING` projections.
3. **Add missing database indexes & SQLite concurrency pragmas:**
   - **Missing indexes:** `sources(system_id)` (used by `LEFT JOIN` and FK cascade), `videos(source_id)`, `systems(name_sort)`. Add a migration with these indexes.
   - **SQLite pragmas (`api/src/core/database.py`):** Enable `PRAGMA journal_mode=WAL` and `PRAGMA busy_timeout=5000` alongside `PRAGMA foreign_keys=ON` so concurrent async reads/writes don't hit `OperationalError: database is locked`.
   - **Read vs write transactions (`api/src/core/database.py:22-24`):** `get_db` wraps every request — including read-only `GET`s — in `async with engine.begin()`. Consider `get_db_read` (`engine.connect()`) vs `get_db_write` (`engine.begin()`), or use `AsyncSession` / explicit commit in write endpoints.
4. **Prevent column-list duplication & consider SQLAlchemy Core `Table` definitions:**
   - `systems/repository.py` repeats the 6 column names 4 times (unlike `sources/repository.py` which defines `_SOURCE_COLUMNS`).
   - As `videos` and future tables arrive, defining lightweight SQLAlchemy Core `Table` objects in `models.py` / `tables.py` (no ORM needed) gives you: safe column references, zero typo-prone raw SQL strings, clean dynamic filtering (`platform`, `system_id`, `status` — which you'll soon want for `sources` and `videos`!), and optional Alembic `autogenerate`.
   - Even if you stick with raw SQL, extract `_SYSTEM_COLUMNS` and keep `list_*` + `get_*_count` sharing a single filter builder (or use `COUNT(*) OVER()` so list and count queries can never drift out of sync).
5. **Consistent Vietnamese sorting across entities:**
   - `systems` maintains `name_sort` and `description_sort` for proper Vietnamese sorting (`Đ`/`đ` + accents), whereas `sources` only uses `systems.name_sort` and sorts `name_translated`, `topic`, `niche`, `note` raw (so Vietnamese sorting is inconsistent between the two pages). Decide which text columns need `*_sort` keys and apply the rule consistently.
6. **REST API ergonomics & future-proofing:**
   - Return `201 Created` (`status_code=status.HTTP_201_CREATED`) on `POST /systems` and `POST /sources`.
   - Give `GET /systems` and `GET /sources` sensible query defaults (`search: str = ""`, `sorting: str = ""`, `limit: int = 20`, `offset: int = 0`) so direct API/Swagger calls don't require all 4 params.
   - For bulk delete, consider `POST /systems/bulk-delete` (or `DELETE /systems/{id}` for single delete) — `DELETE` with a JSON request body works in `fetch`, but is stripped by some proxies/tools and discouraged in OpenAPI specs.
   - Add a lightweight `GET /health` endpoint and consider a `/api/v1` prefix (or router group) before adding `videos` and external consumers.
   - Make `Settings` resolve `.env` relative to `api/` (e.g. `Path(__file__).resolve().parents[2] / ".env"`) so running commands from the repo root still loads `api/.env`.
   - Simplify `normalize_text` signature (`api/src/utils/text.py:4`) from `values: list[str | None]` to `*values: str | None` (or `Iterable[str | None]`) and remove the redundant list comprehension `[value for value in values]`, so callers can write `normalize_text(search)` instead of `normalize_text([search])`.
   - Standardize Alembic migration downgrades (`DROP TABLE IF EXISTS ...` in all migrations — `sources` and `videos` currently omit `IF EXISTS`).

---

## 5. Testing & Reliability Gaps

1. **Test fixture bugs (`api/tests/conftest.py:39-50`):**
   - `test_engine` does **not** attach the `PRAGMA foreign_keys=ON` listener (unlike production `src/core/database.py`), so FK/cascade behavior is completely untested in tests!
   - `test_engine` is never disposed in `finally:` (meanwhile `app`'s lifespan disposes the global `engine`, leaving `test_engine` connections open).
   - **Fix:** Extract a shared `create_db_engine(url, dialect)` factory used by both `database.py` and `conftest.py`, and call `asyncio.run(test_engine.dispose())` in `conftest.py`'s `finally`.
2. **Backend test coverage gaps:**
   - Currently 13 tests cover only `platform` validation and 3 sorting scenarios.
   - **Add tests for:** full CRUD lifecycle (create/get/update/delete + 404/409 cases), `PATCH` preserving omitted fields (e.g. `url`), bulk delete (partial/missing IDs + 404 when 0 deleted), Vietnamese accent-insensitive search, pagination (`limit`/`offset`/`totalItems`), invalid `sorting` expressions (422), and system rename/delete effect on `sources`.
3. **Frontend tests:**
   - Zero tests currently exist in `web/`. Adding Vitest with a handful of fast unit tests for `generatePageNumbers`, `timeAgo`, `toFieldErrors`, `useTable` state transitions, and Zod form schemas gives high confidence at minimal cost.

---

## Prioritized Action Plan

### Quick Wins (1–2 hours, high impact)
1. Fix `EditSourceDialog` / `PATCH /sources/{id}` wiping `url` (Section 1.1).
2. Fix CORS port mismatch (`3001` vs `3000`) and move origins to `Settings` (Section 1.2).
3. Fix `Textarea` ignoring `error` prop + `Input`/`Textarea` swallowing `className` (Sections 1.8, 1.13).
4. Rename `useInvalidateSources` -> `useInvalidateSystems` and invalidate `["sources"]` on system update/delete (Sections 1.4, 2).
5. Reset `pageIndex` on search change; clear selection & clamp page after delete; pass `isLoading={isPending}` on `SystemsPage`; wire `disabled` on pagination buttons (Sections 1.6, 1.7, 1.13).
6. Add logging in global 500 handler (`api/src/core/exceptions.py`) and call `super().__init__` in custom exceptions (Sections 1.9, 1.13).
7. Add `@biomejs/biome` to `web/package.json`, re-enable unused-var checks, fix `main.tsx:6` warning, add `pydantic-settings` to `api/pyproject.toml` (Section 3.3).

### Before Adding `videos` (clean foundation)
1. Decide `sources.system_id` FK (`ON DELETE SET NULL` vs `CASCADE` with clear dialog warning) and fix stale `sources.search_text` on system rename (Sections 1.3, 1.5).
2. Fix `last_fetched`/`published_at` column types (`INTEGER` -> `TEXT` ISO-8601) and add DB indexes + WAL/busy_timeout pragmas (Sections 1.11, 4.2).
3. Clean up `schemas.ts` camelCase/snake_case mismatch and remove `search_text` from API responses (Sections 3.1, 4.2).
4. Extract shared frontend primitives: unified `DataTableToolbar`, `ConfirmDeleteDialog`, `Select`, `useCrudDialogs`, `cn()`, `toListQueryParams` (Section 4.1).
5. Refactor backend sorting to explicit per-entity allowlists + shared `build_order_by`, tighten `IntegrityError` handling, and enforce `external_id` min-length validation (Sections 1.10, 1.13, 4.2).

### As the Project Grows
1. Adopt SQLAlchemy Core `Table` definitions for type-safe queries and composable filters (`platform`, `systemId`, `status`).
2. Fix `conftest.py` FK pragma + engine disposal and expand backend CRUD/edge-case tests + add Vitest unit tests for frontend utilities/schemas (Section 5).
3. Add `ApiError`, AbortSignal cancellation, `QueryClient` defaults, and router `ErrorBoundary` / 404 route (Section 4.1).
