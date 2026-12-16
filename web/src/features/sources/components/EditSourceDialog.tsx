import { SourceFormDialog } from "@/features/sources/components/SourceFormDialog";
import { useUpdateSource } from "@/features/sources/hooks";
import type { Source } from "@/features/sources/schemas";

export function EditSourceDialog({
  onClose,
  sourceToEdit,
}: {
  onClose: () => void;
  sourceToEdit: Source;
}) {
  const { mutateAsync, isPending, error, reset } = useUpdateSource();
  const fallbackSystemOption =
    sourceToEdit.systemId && sourceToEdit.systemName
      ? { id: sourceToEdit.systemId, name: sourceToEdit.systemName }
      : null;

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
      fallbackSystemOption={fallbackSystemOption}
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
