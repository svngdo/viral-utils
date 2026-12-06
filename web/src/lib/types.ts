export type Page<T> = {
  // Items on the current page
  pageItems: T[];
  // Total number of items across all pages
  totalItems: number;
};

export type SelectOption = {
  id: string;
  name: string;
};
