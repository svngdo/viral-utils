import type { SystemFormError, SystemFormValues } from "@/features/systems/schemas";

export const DEFAULT_SYSTEM_FORM_DATA: SystemFormValues = {
  name: "",
  description: "",
};

export const DEFAULT_SYSTEM_FORM_ERRORS: SystemFormError = {
  ...DEFAULT_SYSTEM_FORM_DATA,
};
