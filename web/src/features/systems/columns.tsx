import { type ColumnDef, createSelectColumn } from "@/components/data-table";
import { Button } from "@/components/ui/Button";
import type { System } from "@/features/systems/schemas";
import { formatDate } from "@/lib/formatters";

export type SystemTableMeta = {
  onDelete?: (system: System) => void;
};

export const columns: ColumnDef<System, SystemTableMeta>[] = [
  createSelectColumn(),
  {
    id: "name",
    header: "Name",
    cell: ({ row }) => row.name,
    sortable: true,
  },
  {
    id: "description",
    header: "Description",
    className: "max-w-80",
    cell: ({ row }) => row.description,
    sortable: true,
  },
  {
    id: "createdAt",
    header: "Created At",
    cell: ({ row }) => formatDate(row.createdAt),
    sortable: true,
  },
  {
    id: "updatedAt",
    header: "Updated At",
    cell: ({ row }) => formatDate(row.updatedAt),
    sortable: true,
  },
  {
    id: "actions",
    className: "w-px text-right",
    cell: ({ row, table }) => (
      <div className="space-x-2">
        <Button variant="secondary" onClick={() => table.meta.onDelete?.(row)}>
          Delete
        </Button>
      </div>
    ),
    interactive: true,
  },
];
