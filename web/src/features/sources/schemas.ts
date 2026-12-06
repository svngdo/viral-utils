import { z } from "zod";
import { PLATFORMS } from "@/features/sources/constants";
import { nullableText, REQUIRED_MESSAGE, requiredText } from "@/lib/zod";

export type Platform = (typeof PLATFORMS)[number];

const platformSchema = z.enum(PLATFORMS, { error: REQUIRED_MESSAGE });

export type Source = {
  id: string;
  systemId: string | null;
  systemName: string | null;
  platform: Platform;
  externalId: string;
  nameOriginal: string | null;
  nameTranslated: string | null;
  url: string | null;
  topic: string | null;
  niche: string | null;
  note: string | null;
  lastFetched: string | null;
  createdAt: string;
  updatedAt: string;
};

export const sourceFormSchema = z.object({
  systemId: nullableText,
  platform: z.string().pipe(platformSchema),
  externalId: requiredText,
  nameOriginal: nullableText,
  nameTranslated: nullableText,
  url: nullableText,
  topic: nullableText,
  niche: nullableText,
  note: nullableText,
});

export type SourceFormValues = z.input<typeof sourceFormSchema>;

export type SourceFormData = z.output<typeof sourceFormSchema>;

export type SourceFormError = Partial<Record<keyof SourceFormValues, string>>;
