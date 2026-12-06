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
  listSystemOptions,
  listSystems,
  updateSystem,
} from "@/features/systems/api";
import { queryKeys } from "@/lib/queryKeys";

function useInvalidateSystems(includeSources = false) {
  const queryClient = useQueryClient();
  return () => {
    void queryClient.invalidateQueries({ queryKey: queryKeys.systems.all });
    if (includeSources) {
      void queryClient.invalidateQueries({ queryKey: queryKeys.sources.all });
    }
  };
}

export function useSystemsQuery(tableState: TableState) {
  const { pagination, sorting, debouncedSearch } = tableState;

  return useQuery({
    queryKey: queryKeys.systems.list(pagination, sorting, debouncedSearch),
    queryFn: ({ signal }) =>
      listSystems({ pagination, sorting, search: debouncedSearch }, signal),
    placeholderData: keepPreviousData,
  });
}

export function useSystemOptions() {
  return useQuery({
    queryKey: queryKeys.systems.options(),
    queryFn: ({ signal }) => listSystemOptions(signal),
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
  const invalidateSystemsAndSources = useInvalidateSystems(true);

  return useMutation({
    mutationFn: updateSystem,
    onSuccess: invalidateSystemsAndSources,
  });
}

export function useDeleteSystems() {
  const invalidateSystemsAndSources = useInvalidateSystems(true);

  return useMutation({
    mutationFn: deleteSystems,
    onSuccess: invalidateSystemsAndSources,
  });
}
