import { Button } from "@/components/Button";
import type { ColumnDef } from "@/components/DataTable/types";
import { timeAgo } from "@/lib/formatters";
import { PLATFORM_LABELS, type Source } from "@/pages/sources/types";

export type SourceMeta = {
  onEdit?: (source: Source) => void;
  onDelete?: (source: Source) => void;
};

export const columns: ColumnDef<Source, SourceMeta>[] = [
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
    id: "systemName",
    header: "System Name",
    headerClassName: "w-50",
    cell: ({ row }) => row.systemName ?? "-",
    sortable: true,
  },
  {
    id: "platform",
    header: "Platform",
    headerClassName: "w-30",
    cell: ({ row }) => PLATFORM_LABELS[row.platform],
    sortable: true,
  },
  {
    id: "nameTranslated",
    header: "Translated Name",
    headerClassName: "w-50",
    cell: ({ row }) => row.nameTranslated ?? "-",
    sortable: true,
  },
  {
    id: "url",
    header: "Url",
    headerClassName: "w-40",
    cell: ({ row }) =>
      row.url ? (
        <span className="block max-w-20 truncate" title={row.url}>
          {row.url}
        </span>
      ) : (
        "-"
      ),
  },
  {
    id: "topic",
    header: "Topic",
    headerClassName: "w-50",
    cell: ({ row }) => row.topic,
    sortable: true,
  },
  {
    id: "niche",
    header: "Niche",
    headerClassName: "w-50",
    cell: ({ row }) => row.niche,
    sortable: true,
  },
  {
    id: "note",
    header: "Note",
    headerClassName: "w-50",
    cell: ({ row }) => row.note,
    sortable: true,
  },
  {
    id: "lastFetched",
    header: "Last Fetched",
    headerClassName: "w-40",
    cell: ({ row }) => timeAgo(row.lastFetched),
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
