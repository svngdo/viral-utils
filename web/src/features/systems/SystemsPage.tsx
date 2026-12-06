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
import { columns, type SystemTableMeta } from "@/features/systems/columns";
import { SystemDialogs } from "@/features/systems/components/SystemDialogs";
import { useSystemsQuery } from "@/features/systems/hooks";
import type { System } from "@/features/systems/schemas";
import { useCrudDialogs } from "@/hooks/useCrudDialogs";

export function SystemsPage() {
  const tableState = useTableState();
  const { data, isPending, isFetching, error } = useSystemsQuery(tableState);
  const dialogs = useCrudDialogs<System>();

  const table = useTable<System, SystemTableMeta>({
    data: data?.pageItems ?? [],
    totalItems: data?.totalItems ?? 0,
    getRowId: (row: System) => row.id,
    meta: {
      onDelete: (system: System) => dialogs.openDelete([system.id]),
    },
    ...tableState,
  });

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
            <DataTableToolbar
              search={table.search}
              onSearchChange={table.setSearch}
              searchPlaceholder="Search systems..."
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

      <SystemDialogs
        dialog={dialogs.dialog}
        onClose={dialogs.close}
        onDeleted={table.clearRowSelection}
      />
    </Page>
  );
}
