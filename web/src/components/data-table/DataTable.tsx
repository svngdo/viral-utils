import { DataTableHeader } from "@/components/data-table/DataTableHeader";
import type { ColumnDef, Table } from "@/components/data-table/types";
import { Spinner } from "@/components/ui/Spinner";

export function DataTable<TData, TMeta>({
  table,
  columns,
  isLoading,
  loadingMessage,
  emptyMessage = "No results.",
  onRowDoubleClick,
}: {
  table: Table<TData, TMeta>;
  columns: ColumnDef<TData, TMeta>[];
  isLoading?: boolean;
  loadingMessage?: string;
  emptyMessage?: string;
  onRowDoubleClick?: (row: TData) => void;
}) {
  const rows = table.data;

  function isInteractiveTarget(e: React.SyntheticEvent) {
    return (
      e.target instanceof Element && e.target.closest("[data-interactive]") !== null
    );
  }

  return (
    <div className="w-full overflow-x-auto">
      <table className="w-full table-auto border-collapse text-sm">
        <thead className="border-b border-gray-200">
          <tr>
            {columns.map((column) => (
              <DataTableHeader key={column.id} table={table} column={column} />
            ))}
          </tr>
        </thead>

        <tbody className="divide-y divide-gray-200">
          {isLoading ? (
            <FullRow colSpan={columns.length}>
              <Spinner label={loadingMessage} />
            </FullRow>
          ) : rows.length === 0 ? (
            <FullRow colSpan={columns.length}>{emptyMessage}</FullRow>
          ) : (
            rows.map((row, index) => {
              const rowId = table.getRowId(row, index);
              const isSelected = !!table.rowSelection[rowId];

              return (
                <tr
                  key={rowId}
                  aria-selected={isSelected}
                  className={[
                    isSelected ? "bg-gray-100" : "hover:bg-gray-50",
                    "cursor-pointer select-none",
                  ].join(" ")}
                  onClick={(e) => {
                    if (isInteractiveTarget(e)) return;
                    table.togglePageRowSelected(rowId);
                  }}
                  onDoubleClick={(e) => {
                    if (isInteractiveTarget(e)) return;
                    onRowDoubleClick?.(row);
                  }}
                >
                  {columns.map((column) => (
                    <td
                      key={column.id}
                      data-interactive={column.interactive || undefined}
                      className={[
                        "truncate px-3 py-2",
                        column.className,
                        column.interactive && "cursor-default",
                      ]
                        .filter(Boolean)
                        .join(" ")}
                    >
                      {typeof column.cell === "function"
                        ? column.cell({ table, row, column })
                        : column.cell}
                    </td>
                  ))}
                </tr>
              );
            })
          )}
        </tbody>
      </table>
    </div>
  );
}

function FullRow({
  colSpan,
  children,
}: {
  colSpan: number;
  children: React.ReactNode;
}) {
  return (
    <tr className="text-center">
      <td colSpan={colSpan} className="px-3 py-2">
        {children}
      </td>
    </tr>
  );
}
