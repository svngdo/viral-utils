import { z } from "zod";
import { nullableText } from "@/lib/zod";

export type System = {
  id: string;
  name: string;
  description: string | null;
  createdAt: string;
  updatedAt: string;
};

export const systemFormSchema = z.object({
  name: z.string().trim().min(2, "Name must be at least 2 characters."),
  description: nullableText,
});

export type SystemFormValues = z.input<typeof systemFormSchema>;
export type SystemFormData = z.output<typeof systemFormSchema>;
export type SystemFormError = Partial<Record<keyof SystemFormValues, string>>;
