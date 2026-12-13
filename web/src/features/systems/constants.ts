import type { SystemFormErrors, SystemFormValues } from "@/features/systems/schemas";

export const DEFAULT_SYSTEM_FORM_VALUES: SystemFormValues = {
  name: "",
  description: "",
};

export const DEFAULT_SYSTEM_FORM_ERRORS: SystemFormErrors = {
  ...DEFAULT_SYSTEM_FORM_VALUES,
};
