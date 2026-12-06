import type { ColumnDef, Table } from "@/components/data-table/types";

export function DataTableHeader<TData, TMeta = unknown>({
  table,
  column,
}: {
  table: Table<TData, TMeta>;
  column: ColumnDef<TData, TMeta>;
}) {
  const sort = table.sorting.find((s) => s.id === column.id);
  const content =
    typeof column.header === "function"
      ? column.header({ table, column })
      : column.header;

  return (
    <th className={column.className}>
      {column.sortable ? (
        <button
          type="button"
          className="h-full w-full rounded px-1 py-0.5 text-left hover:bg-gray-100"
          onClick={() => table.toggleSorting(column.id)}
        >
          {content}
          {sort && (sort.desc ? " ↓" : " ↑")}
        </button>
      ) : (
        content
      )}
    </th>
  );
}
