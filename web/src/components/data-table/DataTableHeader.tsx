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

  return (
    <th
      className={[
        "truncate text-left text-sm font-medium text-gray-500",
        !column.sortable && "px-3 py-2.5",
        column.className,
      ]
        .filter(Boolean)
        .join(" ")}
    >
      {column.sortable ? (
        <button
          type="button"
          className="flex h-full w-full items-center gap-1 px-3 py-2.5 text-left"
          onClick={() => table.toggleSorting(column.id)}
        >
          <span className="truncate">{content}</span>
          {sort && (sort.desc ? "↓" : "↑")}
        </button>
      ) : (
        content
      )}
    </th>
  );
}
