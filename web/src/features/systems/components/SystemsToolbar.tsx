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

      <Button variant="outline" onClick={onReload} disabled={isReloading}>
        {isReloading ? "Reloading..." : "Reload"}
      </Button>
    </div>
  );
}
