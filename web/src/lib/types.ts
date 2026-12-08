export type Page<T> = {
  // Items on the current page
  items: T[];
  // Total number of items across all pages
  total: number;
};

export type SelectOption = {
  id: string;
  name: string;
};
