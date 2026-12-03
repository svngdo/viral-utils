import { Button } from "@/components/Button";
import { DataTable } from "@/components/DataTable/DataTable";
import { DataTablePagination } from "@/components/DataTable/DataTablePagination";
import { useTable } from "@/components/DataTable/useTable";
import { useTableState } from "@/components/DataTable/useTableState";
import {
  Page,
  PageActions,
  PageContent,
  PageHeader,
  PageTitle,
} from "@/components/Page";
import { columns, type SourceMeta } from "@/pages/sources/columns";
import { useSourcesQuery } from "@/pages/sources/hooks";
import { SourceDialogs, useSourceDialogs } from "@/pages/sources/SourceDialogs";
import { SourcesToolbar } from "@/pages/sources/SourcesToolbar";
import type { Source } from "@/pages/sources/types";

export function SourcesPage() {
  const tableState = useTableState();
  const { data, isPending, error } = useSourcesQuery(tableState);
  const dialogs = useSourceDialogs();

  const table = useTable<Source, SourceMeta>({
    data: data?.pageItems ?? [],
    totalItems: data?.totalItems ?? 0,
    getRowId: (row: Source) => row.id,
    meta: {
      onEdit: dialogs.openEdit,
      onDelete: (source: Source) => dialogs.openDelete([source.id]),
    },
    ...tableState,
  });

  return (
    <Page>
      <PageHeader>
        <PageTitle>Sources</PageTitle>
        <PageActions>
          {!error && (
            <Button variant="default" onClick={dialogs.openCreate}>
              Add Source
            </Button>
          )}
        </PageActions>
      </PageHeader>

      <PageContent>
        {error ? (
          <span>Error: {error.message}</span>
        ) : (
          <>
            <SourcesToolbar
              search={table.search}
              onSeachChange={table.setSearch}
              selectedCount={table.selectedIds.length}
              onDeleteSelected={() => dialogs.openDelete(table.selectedIds)}
            />

            <DataTable
              table={table}
              columns={columns}
              isLoading={isPending}
              onRowDoubleClick={dialogs.openEdit}
            />

            {!isPending && <DataTablePagination table={table} />}
          </>
        )}
      </PageContent>

      <SourceDialogs dialog={dialogs.dialog} onClose={dialogs.close} />
    </Page>
  );
}
