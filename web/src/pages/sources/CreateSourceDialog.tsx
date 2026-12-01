import { DEFAULT_SOURCE_FORM_DATA } from "@/pages/sources/constants";
import { useCreateSource } from "@/pages/sources/hooks";
import { SourceFormDialog } from "@/pages/sources/SourceFormDialog";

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
