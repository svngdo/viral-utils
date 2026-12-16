import { useEffect } from "react";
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

export function SourcesPage() {
  const tableState = useTableState();
  const { pagination, setPagination, setRowSelection } = tableState;
  const { data, isPending, isFetching, isPlaceholderData, error, refetch } =
    useSourcesQuery(tableState);
  const invalidateSources = useInvalidateSources();
  const dialogs = useSourceDialogs();

  useEffect(() => {
    if (isPlaceholderData || !data) return;
    const totalPages = Math.ceil(data.totalItems / pagination.pageSize);
    const lastPageIndex = Math.max(0, totalPages - 1);
    if (pagination.pageIndex > lastPageIndex) {
      setPagination((prev) => ({ ...prev, pageIndex: lastPageIndex }));
      setRowSelection({});
    }
  }, [
    data,
    isPlaceholderData,
    pagination.pageIndex,
    pagination.pageSize,
    setPagination,
    setRowSelection,
  ]);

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

  const willEmptyPage =
    dialogs.dialog?.type === "delete" &&
    dialogs.dialog.ids.length >= table.data.length &&
    table.pageIndex > 0;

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
          <Button variant="default" onClick={dialogs.openCreate}>
            Add Source
          </Button>
        </PageActions>
      </PageHeader>

      <PageContent>
        <SourcesToolbar
          search={table.search}
          onSearchChange={table.setSearch}
          selectedCount={table.selectedIds.length}
          onDeleteSelected={() => dialogs.openDelete(table.selectedIds)}
          onReload={handleReload}
          isReloading={isFetching}
        />

        {error ? (
          <div className="flex items-center justify-between gap-4 rounded-md border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700">
            <span>Failed to load sources: {error.message}</span>
            <Button
              variant="outline"
              onClick={() => void refetch()}
              disabled={isFetching}
            >
              Retry
            </Button>
          </div>
        ) : (
          <>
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
        willEmptyPage={willEmptyPage}
        onClose={dialogs.close}
        onDeleted={handleDeleted}
      />
    </Page>
  );
}
