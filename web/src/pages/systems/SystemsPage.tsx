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
import { columns, type SystemsMeta } from "@/pages/systems/columns";
import { useSystemsQuery } from "@/pages/systems/hooks";
import { SystemDialogs, useSystemDialogs } from "@/pages/systems/SystemDialogs";
import { SystemsToolbar } from "@/pages/systems/SystemsToolbar";
import type { System } from "@/pages/systems/types";

export function SystemsPage() {
  const tableState = useTableState({
    defaultSorting: [
      {
        id: "updatedAt",
        desc: true,
      },
    ],
  });

  const { data, isPending, error } = useSystemsQuery(tableState);

  const systems = data?.items ?? [];
  const totalSystems = data?.total ?? 0;

  const dialogs = useSystemDialogs();

  const table = useTable<System, SystemsMeta>({
    data: systems,
    totalItems: totalSystems,
    getRowId: (row: System) => row.id,
    meta: {
      onEdit: dialogs.openEdit,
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
            <SystemsToolbar
              search={table.search}
              onSeachChange={table.setSearch}
              selectedCount={table.selectedIds.length}
              onDeleteSelected={() => dialogs.openDelete(table.selectedIds)}
            />

            <DataTable table={table} columns={columns} />

            {!isPending && <DataTablePagination table={table} />}
          </>
        )}
      </PageContent>

      <SystemDialogs dialog={dialogs.dialog} onClose={dialogs.close} />
    </Page>
  );
}
