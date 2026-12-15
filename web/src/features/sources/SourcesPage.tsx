import {
  DataTable,
  DataTablePagination,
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
import { columns, type SourceMeta } from "@/features/sources/columns";
import {
  SourceDialogs,
  useSourceDialogs,
} from "@/features/sources/components/SourceDialogs";
import { SourcesToolbar } from "@/features/sources/components/SourcesToolbar";
import { useInvalidateSources, useSourcesQuery } from "@/features/sources/hooks";
import type { Source } from "@/features/sources/schemas";

const DEFAULT_SORTING = [{ id: "updatedAt", desc: true }];

export function SourcesPage() {
  const tableState = useTableState({ defaultSorting: DEFAULT_SORTING });
  const { data, isPending, isFetching, error } = useSourcesQuery(tableState);
  const invalidateSources = useInvalidateSources();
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

  function handleReload() {
    table.reset();
    invalidateSources();
  }

  function handleDeleted(deletedCount: number) {
    table.clearRowSelection();
    if (deletedCount >= table.data.length && table.pageIndex > 0) {
      table.setPageIndex(table.pageIndex - 1);
    }
  }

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
              onSearchChange={table.setSearch}
              selectedCount={table.selectedIds.length}
              onDeleteSelected={() => dialogs.openDelete(table.selectedIds)}
              onReload={handleReload}
              isReloading={isFetching}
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

      <SourceDialogs
        dialog={dialogs.dialog}
        onClose={dialogs.close}
        onDeleted={handleDeleted}
      />
    </Page>
  );
}
