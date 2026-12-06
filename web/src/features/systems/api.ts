import type { PaginationState, SortingState } from "@/components/data-table/types";
import type { System, SystemFormData } from "@/features/systems/schemas";
import { api } from "@/lib/api";
import type { Page, SelectOption } from "@/lib/types";

export async function getSystems(params: {
  pagination: PaginationState;
  sorting: SortingState;
  search: string;
}): Promise<Page<System>> {
  return await api<Page<System>>("/systems", {
    params: {
      search: params.search,
      sorting: params.sorting
        .map(({ id, desc }) => `${id}${desc ? " desc" : ""}`)
        .join(","),
      limit: params.pagination.pageSize,
      offset: params.pagination.pageIndex * params.pagination.pageSize,
    },
  });
}

export async function getSystemOptions(): Promise<SelectOption[]> {
  return await api<SelectOption[]>("/systems/options", { method: "GET" });
}

export async function createSystem({
  data,
}: {
  data: SystemFormData;
}): Promise<System> {
  return await api<System>("/systems", {
    method: "POST",
    body: JSON.stringify(data),
  });
}

export async function updateSystem({
  id,
  data,
}: {
  id: string;
  data: SystemFormData;
}): Promise<System> {
  return await api<System>(`/systems/${id}`, {
    method: "PATCH",
    body: JSON.stringify(data),
  });
}

export async function deleteSystems({ ids }: { ids: Array<string> }): Promise<void> {
  await api<void>("/systems", {
    method: "DELETE",
    body: JSON.stringify({ ids }),
  });
}
