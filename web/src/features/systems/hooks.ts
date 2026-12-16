import {
  keepPreviousData,
  useMutation,
  useQuery,
  useQueryClient,
} from "@tanstack/react-query";
import type { TableState } from "@/components/data-table/types";
import {
  createSystem,
  deleteSystems,
  getSystemOptions,
  getSystems,
  updateSystem,
} from "@/features/systems/api";
import { queryKeys } from "@/lib/queryKeys";

export function useInvalidateSystems() {
  const queryClient = useQueryClient();
  return () => {
    void queryClient.invalidateQueries({ queryKey: queryKeys.systems });
  };
}

function useInvalidateSystemsAndSources() {
  const queryClient = useQueryClient();
  return () => {
    void queryClient.invalidateQueries({ queryKey: queryKeys.systems });
    void queryClient.invalidateQueries({ queryKey: queryKeys.sources });
  };
}

export function useSystemsQuery(tableState: TableState) {
  const { pagination, sorting, debouncedSearch } = tableState;

  return useQuery({
    queryKey: [...queryKeys.systems, pagination, sorting, debouncedSearch],
    queryFn: () => getSystems({ pagination, sorting, search: debouncedSearch }),
    placeholderData: keepPreviousData,
  });
}

export function useSystemOptions() {
  return useQuery({
    queryKey: queryKeys.systemOptions,
    queryFn: getSystemOptions,
  });
}

export function useCreateSystem() {
  const invalidateSystems = useInvalidateSystems();

  return useMutation({
    mutationFn: createSystem,
    onSuccess: invalidateSystems,
  });
}

export function useUpdateSystem() {
  const invalidate = useInvalidateSystemsAndSources();

  return useMutation({
    mutationFn: updateSystem,
    onSuccess: invalidate,
  });
}

export function useDeleteSystems() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: ({ ids }: { ids: string[]; refetch?: boolean }) =>
      deleteSystems({ ids }),
    onSuccess: (_data, { refetch = true }) => {
      void queryClient.invalidateQueries({
        queryKey: queryKeys.systems,
        refetchType: refetch ? "active" : "none",
      });
      void queryClient.invalidateQueries({ queryKey: queryKeys.sources });
    },
  });
}
