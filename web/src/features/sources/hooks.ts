import {
  keepPreviousData,
  useMutation,
  useQuery,
  useQueryClient,
} from "@tanstack/react-query";
import type { TableState } from "@/components/data-table/types";
import {
  createSource,
  deleteSources,
  listSources,
  updateSource,
} from "@/features/sources/api";
import { queryKeys } from "@/lib/queryKeys";

function useInvalidateSources() {
  const queryClient = useQueryClient();
  return () => queryClient.invalidateQueries({ queryKey: queryKeys.sources.all });
}

export function useSourcesQuery(tableState: TableState) {
  const { pagination, sorting, debouncedSearch } = tableState;

  return useQuery({
    queryKey: queryKeys.sources.list(pagination, sorting, debouncedSearch),
    queryFn: ({ signal }) =>
      listSources({ pagination, sorting, search: debouncedSearch }, signal),
    placeholderData: keepPreviousData,
  });
}

export function useCreateSource() {
  const invalidateSources = useInvalidateSources();

  return useMutation({
    mutationFn: createSource,
    onSuccess: invalidateSources,
  });
}

export function useUpdateSource() {
  const invalidateSources = useInvalidateSources();

  return useMutation({
    mutationFn: updateSource,
    onSuccess: invalidateSources,
  });
}

export function useDeleteSources() {
  const invalidateSources = useInvalidateSources();

  return useMutation({
    mutationFn: deleteSources,
    onSuccess: invalidateSources,
  });
}
