import { SourceFormDialog } from "@/features/sources/components/SourceFormDialog";
import { DEFAULT_SOURCE_FORM_DATA } from "@/features/sources/constants";
import { useCreateSource } from "@/features/sources/hooks";

export function CreateSourceDialog({ onClose }: { onClose: () => void }) {
  const { mutateAsync, isPending, error, reset } = useCreateSource();

  return (
    <SourceFormDialog
      title="Create Source"
      initialValues={{ ...DEFAULT_SOURCE_FORM_DATA }}
      isPending={isPending}
      error={error}
      resetError={reset}
      onSubmit={async (data) => {
        await mutateAsync({ data });
      }}
      onClose={onClose}
    />
  );
}
