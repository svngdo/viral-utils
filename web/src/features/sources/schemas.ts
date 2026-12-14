import { z } from "zod";
import { PLATFORMS } from "@/features/sources/constants";
import { nullableText, REQUIRED_MESSAGE, requiredText } from "@/lib/zod";

const platformSchema = z.enum(PLATFORMS, { error: REQUIRED_MESSAGE });

export const sourceSchema = z.object({
  id: z.string(),
  systemId: z.string().nullable(),
  systemName: z.string().nullable(),
  platform: platformSchema,
  externalId: z.string(),
  nameOriginal: z.string().nullable(),
  nameTranslated: z.string().nullable(),
  url: z.string(),
  topic: z.string().nullable(),
  niche: z.string().nullable(),
  note: z.string().nullable(),
  lastFetched: z.string().nullable(),
  createdAt: z.string(),
  updatedAt: z.string(),
});

export type Source = z.output<typeof sourceSchema>;

export const sourceFormSchema = z.object({
  systemId: nullableText,
  platform: z.string().pipe(platformSchema),
  externalId: requiredText,
  nameOriginal: nullableText,
  nameTranslated: nullableText,
  topic: nullableText,
  niche: nullableText,
  note: nullableText,
});

export type SourceFormValues = z.input<typeof sourceFormSchema>;

export type SourceFormData = z.output<typeof sourceFormSchema>;

export type SourceFormErrors = Partial<Record<keyof SourceFormValues, string>>;
