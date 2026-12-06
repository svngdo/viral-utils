import {
  DataTable,
  DataTablePagination,
  DataTableToolbar,
  useTable,
  useTableState,
} from "@/components/data-table";
import {
  Page,
  PageActions,
  PageContent,
  PageHeader,
  PageTitle,
} from "@/components/layout/Page";
import { Button } from "@/components/ui/Button";
import { columns, type SourceTableMeta } from "@/features/sources/columns";
import { SourceDialogs } from "@/features/sources/components/SourceDialogs";
import { useSourcesQuery } from "@/features/sources/hooks";
import type { Source } from "@/features/sources/schemas";
import { useCrudDialogs } from "@/hooks/useCrudDialogs";

export function SourcesPage() {
  const tableState = useTableState();
  const { data, isPending, isFetching, error } = useSourcesQuery(tableState);
  const dialogs = useCrudDialogs<Source>();

  const table = useTable<Source, SourceTableMeta>({
    data: data?.pageItems ?? [],
    totalItems: data?.totalItems ?? 0,
    getRowId: (row: Source) => row.id,
    meta: {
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
            <DataTableToolbar
              search={table.search}
              onSearchChange={table.setSearch}
              searchPlaceholder="Search sources..."
              selectedCount={table.selectedIds.length}
              onDeleteSelected={() => dialogs.openDelete(table.selectedIds)}
              isUpdating={isFetching && !isPending}
            />

            <DataTable
              table={table}
              columns={columns}
              isLoading={isPending}
              onRowDoubleClick={dialogs.openEdit}
            />

            {!isPending && <DataTablePagination table={table} disabled={isFetching} />}
          </>
        )}
      </PageContent>

      <SourceDialogs
        dialog={dialogs.dialog}
        onClose={dialogs.close}
        onDeleted={table.clearRowSelection}
      />
    </Page>
  );
}
