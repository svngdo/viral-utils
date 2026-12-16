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
  getSources,
  updateSource,
} from "@/features/sources/api";
import { queryKeys } from "@/lib/queryKeys";

export function useInvalidateSources() {
  const queryClient = useQueryClient();
  return () => {
    void queryClient.invalidateQueries({ queryKey: queryKeys.sources });
  };
}

export function useSourcesQuery(tableState: TableState) {
  const { pagination, sorting, debouncedSearch } = tableState;

  return useQuery({
    queryKey: [...queryKeys.sources, pagination, sorting, debouncedSearch],
    queryFn: () => getSources({ pagination, sorting, search: debouncedSearch }),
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
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: ({ ids }: { ids: string[]; refetch?: boolean }) =>
      deleteSources({ ids }),
    onSuccess: (_data, { refetch = true }) => {
      void queryClient.invalidateQueries({
        queryKey: queryKeys.sources,
        refetchType: refetch ? "active" : "none",
      });
    },
  });
}
