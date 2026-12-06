import type { PaginationState, SortingState } from "@/components/data-table/types";

export const queryKeys = {
  systems: {
    all: ["systems"] as const,
    list: (pagination: PaginationState, sorting: SortingState, search: string) =>
      ["systems", "list", pagination, sorting, search] as const,
    options: () => ["systems", "options"] as const,
  },
  sources: {
    all: ["sources"] as const,
    list: (pagination: PaginationState, sorting: SortingState, search: string) =>
      ["sources", "list", pagination, sorting, search] as const,
  },
};
