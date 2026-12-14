import { z } from "zod";

export const systemSchema = z
  .object({
    id: z.string(),
    name: z.string(),
    description: z.string().nullable(),
    created_at: z.string(),
    updated_at: z.string(),
  })
  .transform(({ created_at, updated_at, ...rest }) => ({
    ...rest,
    createdAt: created_at,
    updatedAt: updated_at,
  }));

export const systemFormSchema = z.object({
  name: z.string().trim().min(2, "Name must be at least 2 characters."),
  description: z
    .string()
    .trim()
    .transform((v) => (v === "" ? null : v)),
});

export type System = z.output<typeof systemSchema>;

export type SystemFormValues = z.input<typeof systemFormSchema>;
export type SystemFormData = z.output<typeof systemFormSchema>;
export type SystemFormErrors = Partial<Record<keyof SystemFormValues, string>>;
