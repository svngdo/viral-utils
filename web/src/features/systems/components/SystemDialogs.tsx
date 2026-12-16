import { useState } from "react";
import { CreateSystemDialog } from "@/features/systems/components/CreateSystemDialog";
import { DeleteSystemsDialog } from "@/features/systems/components/DeleteSystemsDialog";
import { EditSystemDialog } from "@/features/systems/components/EditSystemDialog";
import type { System } from "@/features/systems/schemas";

export type DialogState =
  | { type: "create" }
  | { type: "edit"; system: System }
  | { type: "delete"; ids: string[] }
  | null;

type SystemDialogsProps = {
  dialog: DialogState;
  willEmptyPage?: boolean;
  onClose: () => void;
  onDeleted?: (deletedCount: number) => void;
};

export function SystemDialogs({
  dialog,
  willEmptyPage = false,
  onClose,
  onDeleted,
}: SystemDialogsProps) {
  switch (dialog?.type) {
    case "create":
      return <CreateSystemDialog onClose={onClose} />;
    case "edit":
      return <EditSystemDialog systemToEdit={dialog.system} onClose={onClose} />;
    case "delete":
      return (
        <DeleteSystemsDialog
          idsToDelete={dialog.ids}
          willEmptyPage={willEmptyPage}
          onClose={onClose}
          onDeleted={onDeleted}
        />
      );
    default:
      return null;
  }
}

export function useSystemDialogs() {
  const [dialog, setDialog] = useState<DialogState>(null);

  return {
    dialog,
    openCreate: () => setDialog({ type: "create" }),
    openEdit: (system: System) => setDialog({ type: "edit", system }),
    openDelete: (ids: string[]) => setDialog({ type: "delete", ids }),
    close: () => setDialog(null),
  };
}
