import { Button } from "@/components/ui/Button";
import { SearchInput } from "@/components/ui/SearchInput";

export function SystemsToolbar({
  search,
  onSearchChange,
  selectedCount,
  onDeleteSelected,
}: {
  search: string;
  onSearchChange: (v: string) => void;
  selectedCount: number;
  onDeleteSelected: () => void;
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
    </div>
  );
}
