export type Source = {
  id: string;
  systemId: string;
  platform: string;
  externalId: string;
  nameOriginal: string;
  nameTranslated: string;
  url: string;
  topic: string;
  niche: string;
  note: string;
  lastFetched: string;
  createdAt: string;
  updatedAt: string;
};

export type SourceFormData = Pick<
  Source,
  | "systemId"
  | "platform"
  | "externalId"
  | "nameTranslated"
  | "url"
  | "topic"
  | "niche"
  | "note"
>;

export type SourceFormError = SourceFormData;
