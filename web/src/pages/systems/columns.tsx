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
  },
  {
    id: "name",
    header: "Name",
    headerClassName: "min-w-40",
    cell: ({ row }) => row.name,
  },
  {
    id: "description",
    header: "Description",
    headerClassName: "min-w-40",
    cell: ({ row }) => row.description,
  },
  {
    id: "createdAt",
    header: "Created at",
    headerClassName: "max-w-30",
    cell: ({ row }) => formatDateTime(row.createdAt),
  },
  {
    id: "updatedAt",
    header: "Updated at",
    headerClassName: "max-w-30",
    cell: ({ row }) => formatDateTime(row.updatedAt),
  },
  {
    id: "actions",
    headerClassName: "w-40 text-right",
    cell: ({ row, table }) => (
      <div className="space-x-2">
        <Button onClick={() => table.meta.onEdit?.(row)}>Edit</Button>
        <Button variant="secondary" onClick={() => table.meta.onDelete?.(row)}>
          Delete
        </Button>
      </div>
    ),
    cellClassName: "text-right",
  },
];
