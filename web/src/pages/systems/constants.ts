import type { PaginationState } from "@/components/DataTable/types";
import type { SystemFormError, SystemFormValues } from "@/pages/systems/types";

export const DEFAULT_PAGINATION_STATE: PaginationState = {
  pageIndex: 0,
  pageSize: 10,
};

export const DEFAULT_SYSTEM_FORM_DATA: SystemFormValues = {
  name: "",
  description: "",
};

export const DEFAULT_SYSTEM_FORM_ERRORS: SystemFormError = {
  ...DEFAULT_SYSTEM_FORM_DATA,
};
