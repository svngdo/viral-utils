import type { PaginationState, SortingState } from "@/components/data-table/types";
import { buildListParams } from "@/components/data-table/utils";
import type { Source, SourceFormData } from "@/features/sources/schemas";
import { api } from "@/lib/api";
import type { Page } from "@/lib/types";

export async function getSources({
  pagination,
  sorting,
  search,
}: {
  pagination: PaginationState;
  sorting: SortingState;
  search: string;
}) {
  return await api<Page<Source>>("/sources", {
    method: "GET",
    params: buildListParams({ pagination, sorting, search }),
  });
}

export async function createSource({
  data,
}: {
  data: SourceFormData;
}): Promise<Source> {
  return await api<Source>("/sources", {
    method: "POST",
    body: JSON.stringify(data),
  });
}

export async function updateSource({
  id,
  data,
}: {
  id: string;
  data: SourceFormData;
}): Promise<Source> {
  return await api<Source>(`/sources/${id}`, {
    method: "PATCH",
    body: JSON.stringify(data),
  });
}

export async function deleteSources({ ids }: { ids: string[] }): Promise<void> {
  return await api<void>(`/sources`, {
    method: "DELETE",
    body: JSON.stringify({ ids }),
  });
}
