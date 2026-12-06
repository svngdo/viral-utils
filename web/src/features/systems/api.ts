import type { PaginationState, SortingState } from "@/components/data-table/types";
import type { System, SystemFormData } from "@/features/systems/schemas";
import { api, toListQueryParams } from "@/lib/api";
import type { Page, SelectOption } from "@/lib/types";

export async function listSystems(
  params: {
    pagination: PaginationState;
    sorting: SortingState;
    search: string;
  },
  signal?: AbortSignal,
): Promise<Page<System>> {
  return await api<Page<System>>("/systems", {
    method: "GET",
    params: toListQueryParams(params),
    signal,
  });
}

export async function listSystemOptions(signal?: AbortSignal): Promise<SelectOption[]> {
  return await api<SelectOption[]>("/systems/options", {
    method: "GET",
    signal,
  });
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

export async function deleteSystems({ ids }: { ids: string[] }): Promise<void> {
  await api<void>("/systems", {
    method: "DELETE",
    body: JSON.stringify({ ids }),
  });
}
