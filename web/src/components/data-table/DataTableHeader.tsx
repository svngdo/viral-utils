import type { ColumnDef, Table } from "@/components/data-table/types";

export function DataTableHeader<TData, TMeta>({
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

  const ariaSort = column.sortable
    ? sort
      ? sort.desc
        ? "descending"
        : "ascending"
      : "none"
    : undefined;

  return (
    <th aria-sort={ariaSort} className={column.className}>
      {column.sortable ? (
        <button
          type="button"
          className="h-full w-full text-left"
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
