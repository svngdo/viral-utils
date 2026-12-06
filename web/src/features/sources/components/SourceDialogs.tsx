import { CreateSourceDialog } from "@/features/sources/components/CreateSourceDialog";
import { DeleteSourcesDialog } from "@/features/sources/components/DeleteSourcesDialog";
import { EditSourceDialog } from "@/features/sources/components/EditSourceDialog";
import type { Source } from "@/features/sources/schemas";
import type { CrudDialogState } from "@/hooks/useCrudDialogs";

type SourceDialogsProps = {
  dialog: CrudDialogState<Source>;
  onClose: () => void;
  onDeleted?: () => void;
};

export function SourceDialogs({ dialog, onClose, onDeleted }: SourceDialogsProps) {
  switch (dialog?.type) {
    case "create":
      return <CreateSourceDialog onClose={onClose} />;
    case "edit":
      return <EditSourceDialog sourceToEdit={dialog.item} onClose={onClose} />;
    case "delete":
      return (
        <DeleteSourcesDialog
          idsToDelete={dialog.ids}
          onClose={onClose}
          onDeleted={onDeleted}
        />
      );
    default:
      return null;
  }
}
