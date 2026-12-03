import { DEFAULT_SYSTEM_FORM_DATA } from "@/pages/systems/constants";
import { useCreateSystem } from "@/pages/systems/hooks";
import { SystemFormDialog } from "@/pages/systems/SystemFormDialog";

type CreateDialogProps = {
  onClose: () => void;
};

export function CreateSystemDialog({ onClose }: CreateDialogProps) {
  const { mutateAsync, isPending, error, reset } = useCreateSystem();

  return (
    <SystemFormDialog
      title="Create System"
      initialValues={{ ...DEFAULT_SYSTEM_FORM_DATA }}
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
