import { Button } from "@/components/Button";
import type { ColumnDef } from "@/components/DataTable/types";
import { formatDateTime } from "@/lib/formatters";
import type { System } from "@/pages/systems/types";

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
    headerClassName: "w-10",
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
    headerClassName: "min-w-40",
    cell: ({ row }) => row.name,
    sortable: true,
  },
  {
    id: "description",
    header: "Description",
    headerClassName: "min-w-40",
    cell: ({ row }) => row.description,
    sortable: true,
  },
  {
    id: "createdAt",
    header: "Created at",
    headerClassName: "max-w-30",
    cell: ({ row }) => formatDateTime(row.createdAt),
    sortable: true,
  },
  {
    id: "updatedAt",
    header: "Updated at",
    headerClassName: "max-w-30",
    cell: ({ row }) => formatDateTime(row.updatedAt),
    sortable: true,
  },
  {
    id: "actions",
    headerClassName: "w-20 text-right",
    cell: ({ row, table }) => (
      <div className="space-x-2">
        <Button variant="secondary" onClick={() => table.meta.onDelete?.(row)}>
          Delete
        </Button>
      </div>
    ),
    cellClassName: "text-right",
    interactive: true,
  },
];
