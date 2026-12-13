import type { SourceFormErrors, SourceFormValues } from "@/features/sources/schemas";

export const PLATFORMS = ["douyin", "facebook", "youtube", "tiktok"] as const;

export const PLATFORM_LABELS = {
  douyin: "Douyin",
  facebook: "Facebook",
  youtube: "YouTube",
  tiktok: "TikTok",
};

export const DEFAULT_SOURCE_FORM_VALUES: SourceFormValues = {
  systemId: "",
  platform: "",
  externalId: "",
  nameOriginal: "",
  nameTranslated: "",
  topic: "",
  niche: "",
  note: "",
};

export const DEFAULT_SOURCE_FORM_ERRORS: SourceFormErrors = {
  ...DEFAULT_SOURCE_FORM_VALUES,
};
