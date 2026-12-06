import { type ColumnDef, createSelectColumn } from "@/components/data-table";
import { Button } from "@/components/ui/Button";
import type { System } from "@/features/systems/schemas";
import { formatDateTime } from "@/lib/formatters";

export type SystemsMeta = {
  onEdit: (system: System) => void;
  onDelete: (system: System) => void;
};

export const columns: ColumnDef<System, SystemsMeta>[] = [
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
    header: "Created at",
    cell: ({ row }) => formatDateTime(row.createdAt),
    sortable: true,
  },
  {
    id: "updatedAt",
    header: "Updated at",
    cell: ({ row }) => formatDateTime(row.updatedAt),
    sortable: true,
  },
  {
    id: "actions",
    className: "w-px text-right",
    cell: ({ row, table }) => (
      <div className="space-x-2">
        <Button variant="outline" onClick={() => table.meta.onEdit?.(row)}>
          Edit
        </Button>
        <Button variant="secondary" onClick={() => table.meta.onDelete?.(row)}>
          Delete
        </Button>
      </div>
    ),
    interactive: true,
  },
];
