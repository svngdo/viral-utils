import { useState } from "react";
import { CreateDialog } from "@/pages/systems/CreateDialog";
import { DeleteDialog } from "@/pages/systems/DeleteDialog";
import { EditDialog } from "@/pages/systems/EditDialog";
import type { System } from "@/pages/systems/types";

export type DialogState =
  | { type: "create" }
  | { type: "edit"; system: System }
  | { type: "delete"; ids: string[] }
  | null;

type SystemDialogProps = {
  dialog: DialogState;
  onClose: () => void;
};

export function SystemDialogs({ dialog, onClose }: SystemDialogProps) {
  switch (dialog?.type) {
    case "create":
      return <CreateDialog onClose={onClose} />;
    case "edit":
      return <EditDialog systemToEdit={dialog.system} onClose={onClose} />;
    case "delete":
      return <DeleteDialog idsToDelete={dialog.ids} onClose={onClose} />;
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
