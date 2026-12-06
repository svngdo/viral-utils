import type { ReactNode } from "react";
import { Button } from "@/components/ui/Button";
import { SearchInput } from "@/components/ui/SearchInput";

type DataTableToolbarProps = {
  search: string;
  onSearchChange: (value: string) => void;
  searchPlaceholder?: string;
  selectedCount?: number;
  onDeleteSelected?: () => void;
  isUpdating?: boolean;
  actions?: ReactNode;
};

export function DataTableToolbar({
  search,
  onSearchChange,
  searchPlaceholder = "Search...",
  selectedCount = 0,
  onDeleteSelected,
  isUpdating = false,
  actions,
}: DataTableToolbarProps) {
  return (
    <div className="flex w-full items-center justify-between gap-3">
      <div className="flex min-w-0 flex-1 items-center gap-3">
        <SearchInput
          value={search}
          onChange={onSearchChange}
          placeholder={searchPlaceholder}
        />

        {selectedCount > 0 && onDeleteSelected && (
          <Button variant="destructive" onClick={onDeleteSelected}>
            Delete {selectedCount} {selectedCount === 1 ? "item" : "items"}
          </Button>
        )}

        {isUpdating && (
          <span className="shrink-0 text-sm text-gray-500">Updating...</span>
        )}
      </div>

      {actions && <div className="shrink-0">{actions}</div>}
    </div>
  );
}
