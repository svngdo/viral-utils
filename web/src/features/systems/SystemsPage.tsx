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
import { columns, type SystemMeta } from "@/features/systems/columns";
import {
  SystemDialogs,
  useSystemDialogs,
} from "@/features/systems/components/SystemDialogs";
import { SystemsToolbar } from "@/features/systems/components/SystemsToolbar";
import { useInvalidateSystems, useSystemsQuery } from "@/features/systems/hooks";
import type { System } from "@/features/systems/schemas";

const DEFAULT_SORTING = [{ id: "updatedAt", desc: true }];

export function SystemsPage() {
  const tableState = useTableState({ defaultSorting: DEFAULT_SORTING });
  const { pagination, setPagination, setRowSelection } = tableState;
  const { data, isPending, isFetching, isPlaceholderData, error, refetch } =
    useSystemsQuery(tableState);
  const invalidateSystems = useInvalidateSystems();
  const dialogs = useSystemDialogs();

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

  const table = useTable<System, SystemMeta>({
    data: data?.pageItems ?? [],
    totalItems: data?.totalItems ?? 0,
    getRowId: (row: System) => row.id,
    meta: {
      onEdit: dialogs.openEdit,
      onDelete: (system: System) => dialogs.openDelete([system.id]),
    },
    ...tableState,
  });

  const willEmptyPage =
    dialogs.dialog?.type === "delete" &&
    dialogs.dialog.ids.length >= table.data.length &&
    table.pageIndex > 0;

  function handleReload() {
    table.reset();
    invalidateSystems();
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
        <PageTitle>Systems</PageTitle>
        <PageActions>
          <Button variant="default" onClick={dialogs.openCreate}>
            Add System
          </Button>
        </PageActions>
      </PageHeader>

      <PageContent>
        <SystemsToolbar
          search={table.search}
          onSearchChange={table.setSearch}
          selectedCount={table.selectedIds.length}
          onDeleteSelected={() => dialogs.openDelete(table.selectedIds)}
          onReload={handleReload}
          isReloading={isFetching}
        />

        {error ? (
          <div className="flex items-center justify-between gap-4 rounded-md border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700">
            <span>Failed to load systems: {error.message}</span>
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

      <SystemDialogs
        dialog={dialogs.dialog}
        willEmptyPage={willEmptyPage}
        onClose={dialogs.close}
        onDeleted={handleDeleted}
      />
    </Page>
  );
}
