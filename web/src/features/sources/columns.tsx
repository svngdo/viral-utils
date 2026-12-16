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
    header: "Name",
    className: "max-w-50",
    cell: ({ row }) => (
      <>
        <div className="truncate font-medium" title={row.nameTranslated ?? undefined}>
          {row.nameTranslated ?? "-"}
        </div>
        {row.nameOriginal && (
          <div className="truncate text-xs text-gray-500" title={row.nameOriginal}>
            {row.nameOriginal}
          </div>
        )}
      </>
    ),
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
    header: "Topic / Niche",
    className: "max-w-50",
    cell: ({ row }) => (
      <>
        <div className="truncate" title={row.topic ?? undefined}>
          {row.topic ?? "-"}
        </div>
        {row.niche && (
          <div className="truncate text-xs text-gray-500" title={row.niche}>
            {row.niche}
          </div>
        )}
      </>
    ),
    sortable: true,
  },
  {
    id: "url",
    header: "URL",
    className: "w-px",
    cell: ({ row }) =>
      row.url ? (
        <a
          href={row.url}
          target="_blank"
          rel="noopener noreferrer"
          title={row.url}
          className="text-blue-600 hover:underline"
        >
          Open ↗
        </a>
      ) : (
        "-"
      ),
    interactive: true,
  },
  {
    id: "note",
    header: "Note",
    className: "max-w-60",
    cell: ({ row }) =>
      row.note ? (
        <div className="line-clamp-2 whitespace-normal" title={row.note}>
          {row.note}
        </div>
      ) : (
        "-"
      ),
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
      <div className="flex justify-end gap-2">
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
