import type { ColumnDef, Table } from "@/components/DataTable/types";

export function TableHeader<TData, TMeta>({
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
    <th key={column.id} className={column.headerClassName}>
      {column.sortable ? (
        <button type="button" onClick={() => table.toggleSorting(column.id)}>
          {content}
          {sort && (sort.desc ? " ↓" : " ↑")}
        </button>
      ) : (
        content
      )}
    </th>
  );
}
