import { Button } from "@/components/ui/Button";
import { SearchInput } from "@/components/ui/SearchInput";

export function SystemsToolbar({
  search,
  onSearchChange,
  selectedCount,
  onDeleteSelected,
  onReload,
  isReloading = false,
}: {
  search: string;
  onSearchChange: (v: string) => void;
  selectedCount: number;
  onDeleteSelected: () => void;
  onReload: () => void;
  isReloading?: boolean;
}) {
  return (
    <div className="flex w-full items-center justify-between">
      <div className="flex items-center gap-3">
        <SearchInput value={search} onChange={onSearchChange} />
        {selectedCount > 0 && (
          <Button variant="default" onClick={onDeleteSelected}>
            Delete {selectedCount} items
          </Button>
        )}
      </div>

      <Button
        variant="outline"
        onClick={onReload}
        disabled={isReloading}
        className="inline-flex items-center gap-2"
      >
        <svg
          aria-hidden="true"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth={2}
          strokeLinecap="round"
          strokeLinejoin="round"
          className={`h-4 w-4 ${isReloading ? "animate-spin" : ""}`}
        >
          <path d="M21 12a9 9 0 1 1-9-9c2.52 0 4.93 1 6.74 2.74L21 8" />
          <path d="M21 3v5h-5" />
        </svg>
        <span>{isReloading ? "Reloading..." : "Reload"}</span>
      </Button>
    </div>
  );
}
