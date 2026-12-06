import { SourceFormDialog } from "@/features/sources/components/SourceFormDialog";
import { DEFAULT_SOURCE_FORM_VALUES } from "@/features/sources/constants";
import { useCreateSource } from "@/features/sources/hooks";

type CreateSourceDialogProps = {
  onClose: () => void;
};

export function CreateSourceDialog({ onClose }: CreateSourceDialogProps) {
  const { mutateAsync, isPending, error, reset } = useCreateSource();

  return (
    <SourceFormDialog
      title="Create Source"
      initialValues={{ ...DEFAULT_SOURCE_FORM_VALUES }}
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
