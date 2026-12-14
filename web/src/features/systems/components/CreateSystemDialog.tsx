import { SystemFormDialog } from "@/features/systems/components/SystemFormDialog";
import { DEFAULT_SYSTEM_FORM_VALUES } from "@/features/systems/constants";
import { useCreateSystem } from "@/features/systems/hooks";

type CreateDialogProps = {
  onClose: () => void;
};

export function CreateSystemDialog({ onClose }: CreateDialogProps) {
  const { mutateAsync, isPending, error, reset } = useCreateSystem();

  return (
    <SystemFormDialog
      title="Create System"
      initialValues={{ ...DEFAULT_SYSTEM_FORM_VALUES }}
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
