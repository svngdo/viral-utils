import { useState } from "react";

export type CrudDialogState<T> =
  | { type: "create" }
  | { type: "edit"; item: T }
  | { type: "delete"; ids: string[] }
  | null;

export function useCrudDialogs<T>() {
  const [dialog, setDialog] = useState<CrudDialogState<T>>(null);

  return {
    dialog,
    openCreate: () => setDialog({ type: "create" }),
    openEdit: (item: T) => setDialog({ type: "edit", item }),
    openDelete: (ids: string[]) => setDialog({ type: "delete", ids }),
    close: () => setDialog(null),
  };
}
