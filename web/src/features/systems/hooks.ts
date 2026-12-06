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

const QUERY_KEYS = ["systems"];

function useInvalidateSystems() {
  const queryClient = useQueryClient();
  return () => queryClient.invalidateQueries({ queryKey: QUERY_KEYS });
}

export function useSystemsQuery(tableState: TableState) {
  const { pagination, sorting, debouncedSearch } = tableState;

  return useQuery({
    queryKey: [...QUERY_KEYS, pagination, sorting, debouncedSearch],
    queryFn: () => getSystems({ pagination, sorting, search: debouncedSearch }),
    placeholderData: keepPreviousData,
  });
}

export function useSystemOptions() {
  return useQuery({
    queryKey: ["systems", "options"],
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
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: updateSystem,
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: QUERY_KEYS });
      queryClient.invalidateQueries({ queryKey: ["sources"] });
    },
  });
}

export function useDeleteSystems() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: deleteSystems,
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: QUERY_KEYS });
      queryClient.invalidateQueries({ queryKey: ["sources"] });
    },
  });
}
