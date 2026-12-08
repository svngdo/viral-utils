import { Button } from "@/components/Button";
import type { ColumnDef } from "@/components/DataTable/types";
import { timeAgo } from "@/lib/formatters";
import type { Source } from "@/pages/sources/types";

export type SourceMeta = {
  onEdit?: (source: Source) => void;
  onDelete?: (source: Source) => void;
  getSystemName: (systemId: string) => string | undefined;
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
  },
  {
    id: "systemName",
    header: "System Name",
    headerClassName: "w-50",
    cell: ({ table, row }) =>
      row.systemId ? (table.meta.getSystemName(row.systemId) ?? row.systemId) : "-",
  },
  {
    id: "platform",
    header: "Platform",
    headerClassName: "w-30",
    cell: ({ row }) => row.platform,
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
  },
  {
    id: "niche",
    header: "Niche",
    headerClassName: "w-50",
    cell: ({ row }) => row.niche,
  },
  {
    id: "note",
    header: "Note",
    headerClassName: "w-50",
    cell: ({ row }) => row.note,
  },
  {
    id: "lastFetched",
    header: "Last Fetched",
    headerClassName: "w-40",
    cell: ({ row }) => timeAgo(row.lastFetched),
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
