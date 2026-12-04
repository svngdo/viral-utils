import type { ColumnDef } from "@/components/data-table/types";
import { Button } from "@/components/ui/Button";
import type { System } from "@/features/systems/schemas";
import { formatDateTime } from "@/lib/formatters";

export type SystemsMeta = {
  onEdit: (system: System) => void;
  onDelete: (system: System) => void;
};

export const columns: ColumnDef<System, SystemsMeta>[] = [
  {
    id: "select",
    header: ({ table }) =>
      table.data.length > 0 && (
        <input
          type="checkbox"
          className="mx-auto block size-5"
          checked={table.isAllPageRowsSelected}
          onChange={() => table.toggleAllPageRowsSelected()}
        />
      ),
    className: "w-10",
    cell: ({ table, row }) => (
      <input
        type="checkbox"
        className="mx-auto block size-5"
        checked={!!table.rowSelection[row.id]}
        onChange={() => table.togglePageRowSelected(row.id)}
      />
    ),
    interactive: true,
  },
  {
    id: "name",
    header: "Name",
    className: "min-w-40",
    cell: ({ row }) => row.name,
    sortable: true,
  },
  {
    id: "description",
    header: "Description",
    className: "min-w-40",
    cell: ({ row }) => row.description,
    sortable: true,
  },
  {
    id: "createdAt",
    header: "Created at",
    className: "max-w-30",
    cell: ({ row }) => formatDateTime(row.createdAt),
    sortable: true,
  },
  {
    id: "updatedAt",
    header: "Updated at",
    className: "max-w-30",
    cell: ({ row }) => formatDateTime(row.updatedAt),
    sortable: true,
  },
  {
    id: "actions",
    className: "w-20 text-right",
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
