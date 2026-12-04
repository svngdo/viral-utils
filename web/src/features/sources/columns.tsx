import type { ColumnDef } from "@/components/data-table/types";
import { Button } from "@/components/ui/Button";
import { PLATFORM_LABELS } from "@/features/sources/constants";
import type { Source } from "@/features/sources/schemas";
import { timeAgo } from "@/lib/formatters";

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
    id: "nameTranslated",
    header: "Translated Name",
    className: "w-50",
    cell: ({ row }) => row.nameTranslated ?? "-",
    sortable: true,
  },
  {
    id: "platform",
    header: "Platform",
    className: "w-30",
    cell: ({ row }) => PLATFORM_LABELS[row.platform],
    sortable: true,
  },
  {
    id: "systemName",
    header: "System Name",
    className: "w-50",
    cell: ({ row }) => row.systemName ?? "-",
    sortable: true,
  },
  {
    id: "topic",
    header: "Topic",
    className: "w-50",
    cell: ({ row }) => row.topic,
    sortable: true,
  },
  {
    id: "niche",
    header: "Niche",
    className: "w-50",
    cell: ({ row }) => row.niche,
    sortable: true,
  },
  {
    id: "url",
    header: "Url",
    className: "w-40",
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
    id: "note",
    header: "Note",
    className: "w-50",
    cell: ({ row }) => row.note,
    sortable: true,
  },
  {
    id: "lastFetched",
    header: "Last Fetched",
    className: "w-40",
    cell: ({ row }) => timeAgo(row.lastFetched),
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
