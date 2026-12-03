import { z } from "zod";
import { nullableText, REQUIRED_MESSAGE, requiredText } from "@/lib/zod";

export const PLATFORMS = ["douyin", "facebook", "youtube", "tiktok"] as const;

export const PLATFORM_LABELS = {
  douyin: "Douyin",
  facebook: "Facebook",
  youtube: "YouTube",
  tiktok: "TikTok",
};

const platformSchema = z.enum(PLATFORMS, { error: REQUIRED_MESSAGE });

export const sourceSchema = z
  .object({
    id: z.string(),
    system_id: z.string().nullable(),
    system_name: z.string().nullable(),
    platform: platformSchema,
    external_id: z.string(),
    name_original: z.string().nullable(),
    name_translated: z.string().nullable(),
    url: z.string().nullable(),
    topic: z.string().nullable(),
    niche: z.string().nullable(),
    note: z.string().nullable(),
    last_fetched: z.string().nullable(),
    created_at: z.string(),
    updated_at: z.string(),
  })
  .transform((s) => ({
    id: s.id,
    systemId: s.system_id,
    systemName: s.system_name,
    platform: s.platform,
    externalId: s.external_id,
    nameOriginal: s.name_original,
    nameTranslated: s.name_translated,
    url: s.url,
    topic: s.topic,
    niche: s.niche,
    note: s.note,
    lastFetched: s.last_fetched,
    createdAt: s.created_at,
    updatedAt: s.updated_at,
  }));

export type Source = z.output<typeof sourceSchema>;

export const sourceFormSchema = z
  .object({
    systemId: nullableText,
    platform: z.string().pipe(platformSchema),
    externalId: requiredText,
    nameOriginal: nullableText,
    nameTranslated: nullableText,
    topic: nullableText,
    niche: nullableText,
    note: nullableText,
  })
  .transform((v) => ({
    system_id: v.systemId,
    platform: v.platform,
    external_id: v.externalId,
    name_original: v.nameOriginal,
    name_translated: v.nameTranslated,
    topic: v.topic,
    niche: v.niche,
    note: v.note,
  }));

export type SourceFormValues = z.input<typeof sourceFormSchema>;

export type SourceFormData = z.output<typeof sourceFormSchema>;

export type SourceFormError = Partial<Record<keyof SourceFormValues, string>>;
