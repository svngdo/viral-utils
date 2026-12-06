import type { ColumnDef } from "@/components/data-table/types";

export function createSelectColumn<
  TData extends { id: string },
  TMeta = unknown,
>(): ColumnDef<TData, TMeta> {
  return {
    id: "select",
    header: ({ table }) =>
      table.data.length > 0 && (
        <input
          type="checkbox"
          aria-label="Select all rows on page"
          className="mx-auto block size-5"
          ref={(el) => {
            if (el) el.indeterminate = table.isSomePageRowsSelected;
          }}
          checked={table.isAllPageRowsSelected}
          onChange={() => table.toggleAllPageRowsSelected()}
        />
      ),
    className: "w-px",
    cell: ({ table, row }) => (
      <input
        type="checkbox"
        aria-label="Select row"
        className="mx-auto block size-5"
        checked={!!table.rowSelection[row.id]}
        onChange={() => table.togglePageRowSelected(row.id)}
      />
    ),
    interactive: true,
  };
}
