import { useUpdateSource } from "@/pages/sources/hooks";
import { SourceFormDialog } from "@/pages/sources/SourceFormDialog";
import type { Source } from "@/pages/sources/types";

export function EditSourceDialog({
  onClose,
  sourceToEdit,
}: {
  onClose: () => void;
  sourceToEdit: Source;
}) {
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
