import { useState } from "react";
import { CreateSourceDialog } from "@/pages/sources/CreateSourceDialog";
import { DeleteSourcesDialog } from "@/pages/sources/DeleteSourcesDialog";
import { EditSourceDialog } from "@/pages/sources/EditSourceDialog";
import type { Source } from "@/pages/sources/types";

export type DialogState =
  | { type: "create" }
  | { type: "edit"; source: Source }
  | { type: "delete"; ids: string[] }
  | null;

export function SourceDialogs({
  dialog,
  onClose,
}: {
  dialog: DialogState;
  onClose: () => void;
}) {
  switch (dialog?.type) {
    case "create":
      return <CreateSourceDialog onClose={onClose} />;
    case "edit":
      return <EditSourceDialog sourceToEdit={dialog.source} onClose={onClose} />;
    case "delete":
      return <DeleteSourcesDialog idsToDelete={dialog.ids} onClose={onClose} />;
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
