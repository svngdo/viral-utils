import { SourceFormDialog } from "@/features/sources/components/SourceFormDialog";
import { useUpdateSource } from "@/features/sources/hooks";
import type { Source } from "@/features/sources/schemas";

type EditSourceDialogProps = {
  onClose: () => void;
  sourceToEdit: Source;
};

export function EditSourceDialog({ onClose, sourceToEdit }: EditSourceDialogProps) {
  const { mutateAsync, isPending, error, reset } = useUpdateSource();

  return (
    <SourceFormDialog
      title="Edit Source"
      initialValues={{
        systemId: sourceToEdit.systemId ?? "",
        platform: sourceToEdit.platform,
        externalId: sourceToEdit.externalId,
        nameOriginal: sourceToEdit.nameOriginal ?? "",
        nameTranslated: sourceToEdit.nameTranslated ?? "",
        url: sourceToEdit.url ?? "",
        topic: sourceToEdit.topic ?? "",
        niche: sourceToEdit.niche ?? "",
        note: sourceToEdit.note ?? "",
      }}
      isPending={isPending}
      error={error}
      resetError={reset}
      onSubmit={async (data) => {
        await mutateAsync({ id: sourceToEdit.id, data });
      }}
      onClose={onClose}
    />
  );
}
