export type System = {
  id: string;
  name: string;
  description: string | null;
  createdAt: Date;
  updatedAt: Date;
};

export type SystemFormData = Pick<System, "name" | "description">;

export type SystemFormError = SystemFormData;
