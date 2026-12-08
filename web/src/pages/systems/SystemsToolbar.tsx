import { Button } from "@/components/Button";
import { SearchInput } from "@/components/SearchInput";

export function SystemsToolbar({
  search,
  onSeachChange,
  selectedCount,
  onDeleteSelected,
}: {
  search: string;
  onSeachChange: (v: string) => void;
  selectedCount: number;
  onDeleteSelected: () => void;
}) {
  return (
    <div className="flex w-full items-center justify-between">
      <div className="flex items-center gap-3">
        <SearchInput value={search} onChange={onSeachChange} />
        {selectedCount > 0 && (
          <Button variant="default" onClick={onDeleteSelected}>
            Delete {selectedCount} items
          </Button>
        )}
      </div>
    </div>
  );
}
