import {
  keepPreviousData,
  useMutation,
  useQuery,
  useQueryClient,
} from "@tanstack/react-query";
import type { TableState } from "@/components/DataTable/types";
import {
  createSource,
  deleteSources,
  fetchSources,
  updateSource,
} from "@/pages/sources/api";
import type { Source } from "@/pages/sources/types";

const QUERY_KEYS = ["sources"];

function useInvalidateSources() {
  const queryClient = useQueryClient();
  return () => queryClient.invalidateQueries({ queryKey: QUERY_KEYS });
}

export function useSourcesQuery(tableState: TableState<Source>) {
  const { pagination, sorting, debouncedSearch } = tableState;

  return useQuery({
    queryKey: [...QUERY_KEYS, pagination, sorting, debouncedSearch],
    queryFn: () => fetchSources({ pagination, sorting, search: debouncedSearch }),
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

export function useEditSystem() {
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
