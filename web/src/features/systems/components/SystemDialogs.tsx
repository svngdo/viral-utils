import { CreateSystemDialog } from "@/features/systems/components/CreateSystemDialog";
import { DeleteSystemsDialog } from "@/features/systems/components/DeleteSystemsDialog";
import { EditSystemDialog } from "@/features/systems/components/EditSystemDialog";
import type { System } from "@/features/systems/schemas";
import type { CrudDialogState } from "@/hooks/useCrudDialogs";

type SystemDialogsProps = {
  dialog: CrudDialogState<System>;
  onClose: () => void;
  onDeleted?: () => void;
};

export function SystemDialogs({ dialog, onClose, onDeleted }: SystemDialogsProps) {
  switch (dialog?.type) {
    case "create":
      return <CreateSystemDialog onClose={onClose} />;
    case "edit":
      return <EditSystemDialog systemToEdit={dialog.item} onClose={onClose} />;
    case "delete":
      return (
        <DeleteSystemsDialog
          idsToDelete={dialog.ids}
          onClose={onClose}
          onDeleted={onDeleted}
        />
      );
    default:
      return null;
  }
}
