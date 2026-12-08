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
import { columns, type SystemsMeta } from "@/features/systems/columns";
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
  const { data, isPending, isFetching, error } = useSystemsQuery(tableState);
  const invalidateSystems = useInvalidateSystems();
  const dialogs = useSystemDialogs();

  const table = useTable<System, SystemsMeta>({
    data: data?.pageItems ?? [],
    totalItems: data?.totalItems ?? 0,
    getRowId: (row: System) => row.id,
    meta: {
      onEdit: dialogs.openEdit,
      onDelete: (system: System) => dialogs.openDelete([system.id]),
    },
    ...tableState,
  });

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
          {!error && (
            <Button variant="default" onClick={dialogs.openCreate}>
              Add System
            </Button>
          )}
        </PageActions>
      </PageHeader>

      <PageContent>
        {error ? (
          <span>Error: {error.message}</span>
        ) : (
          <>
            <SystemsToolbar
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

      <SystemDialogs
        dialog={dialogs.dialog}
        onClose={dialogs.close}
        onDeleted={handleDeleted}
      />
    </Page>
  );
}
