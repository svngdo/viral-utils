import type { SourceFormError, SourceFormValues } from "@/pages/sources/types";

export const DEFAULT_SOURCE_FORM_DATA: SourceFormValues = {
  systemId: "",
  platform: "",
  externalId: "",
  nameOriginal: "",
  nameTranslated: "",
  topic: "",
  niche: "",
  note: "",
};

export const DEFAULT_SOURCE_FORM_ERRORS: SourceFormError = {
  ...DEFAULT_SOURCE_FORM_DATA,
};
