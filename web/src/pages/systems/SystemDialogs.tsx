import { useState } from "react";
import { CreateSystemDialog } from "@/pages/systems/CreateSystemDialog";
import { DeleteSystemsDialog } from "@/pages/systems/DeleteSystemDialog";
import { EditSystemDialog } from "@/pages/systems/EditSystemDialog";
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
      return <CreateSystemDialog onClose={onClose} />;
    case "edit":
      return <EditSystemDialog systemToEdit={dialog.system} onClose={onClose} />;
    case "delete":
      return <DeleteSystemsDialog idsToDelete={dialog.ids} onClose={onClose} />;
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
