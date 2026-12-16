import { useState } from "react";
import { CreateSourceDialog } from "@/features/sources/components/CreateSourceDialog";
import { DeleteSourcesDialog } from "@/features/sources/components/DeleteSourcesDialog";
import { EditSourceDialog } from "@/features/sources/components/EditSourceDialog";
import type { Source } from "@/features/sources/schemas";

export type DialogState =
  | { type: "create" }
  | { type: "edit"; source: Source }
  | { type: "delete"; ids: string[] }
  | null;

export function SourceDialogs({
  dialog,
  willEmptyPage = false,
  onClose,
  onDeleted,
}: {
  dialog: DialogState;
  willEmptyPage?: boolean;
  onClose: () => void;
  onDeleted?: (deletedCount: number) => void;
}) {
  switch (dialog?.type) {
    case "create":
      return <CreateSourceDialog onClose={onClose} />;
    case "edit":
      return <EditSourceDialog sourceToEdit={dialog.source} onClose={onClose} />;
    case "delete":
      return (
        <DeleteSourcesDialog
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

export function useSourceDialogs() {
  const [dialog, setDialog] = useState<DialogState>(null);

  return {
    dialog,
    openCreate: () => setDialog({ type: "create" }),
    openEdit: (source: Source) => setDialog({ type: "edit", source }),
    openDelete: (ids: string[]) => setDialog({ type: "delete", ids }),
    close: () => setDialog(null),
  };
}
