export type Source = {
  id: string;
  systemId: string | null;
  platform: string;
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

export type SourceFormData = Pick<
  Source,
  | "systemId"
  | "platform"
  | "externalId"
  | "nameOriginal"
  | "nameTranslated"
  | "topic"
  | "niche"
  | "note"
>;

export type SourceFormValues = {
  systemId: string;
  platform: string;
  externalId: string;
  nameOriginal: string;
  nameTranslated: string;
  topic: string;
  niche: string;
  note: string;
};

export type SourceFormError = SourceFormValues;
