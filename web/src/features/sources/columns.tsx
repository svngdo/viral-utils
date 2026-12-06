import { type ColumnDef, createSelectColumn } from "@/components/data-table";
import { Button } from "@/components/ui/Button";
import { PLATFORM_LABELS } from "@/features/sources/constants";
import type { Source } from "@/features/sources/schemas";
import { timeAgo } from "@/lib/formatters";

export type SourceMeta = {
  onEdit?: (source: Source) => void;
  onDelete?: (source: Source) => void;
};

export const columns: ColumnDef<Source, SourceMeta>[] = [
  createSelectColumn(),
  {
    id: "nameTranslated",
    header: "Translated Name",
    className: "max-w-50",
    cell: ({ row }) => row.nameTranslated ?? "-",
    sortable: true,
  },
  {
    id: "platform",
    header: "Platform",
    cell: ({ row }) => PLATFORM_LABELS[row.platform],
    sortable: true,
  },
  {
    id: "systemName",
    header: "System Name",
    cell: ({ row }) => row.systemName ?? "-",
    sortable: true,
  },
  {
    id: "topic",
    header: "Topic",
    cell: ({ row }) => row.topic,
    sortable: true,
  },
  {
    id: "niche",
    header: "Niche",
    cell: ({ row }) => row.niche,
    sortable: true,
  },
  {
    id: "url",
    header: "Url",
    className: "max-w-40",
    cell: ({ row }) => (row.url ? <span title={row.url}>{row.url}</span> : "-"),
  },
  {
    id: "note",
    header: "Note",
    className: "max-w-50",
    cell: ({ row }) => row.note,
    sortable: true,
  },
  {
    id: "lastFetched",
    header: "Last Fetched",
    cell: ({ row }) => timeAgo(row.lastFetched),
    sortable: true,
  },
  {
    id: "actions",
    className: "w-px text-right",
    cell: ({ row, table }) => (
      <div className="space-x-2">
        <Button variant="outline" onClick={() => table.meta.onEdit?.(row)}>
          Edit
        </Button>
        <Button variant="secondary" onClick={() => table.meta.onDelete?.(row)}>
          Delete
        </Button>
      </div>
    ),
    interactive: true,
  },
];
