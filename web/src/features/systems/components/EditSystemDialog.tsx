import { SystemFormDialog } from "@/features/systems/components/SystemFormDialog";
import { useUpdateSystem } from "@/features/systems/hooks";
import type { System } from "@/features/systems/schemas";

type EditSystemDialogProps = {
  onClose: () => void;
  systemToEdit: System;
};

export function EditSystemDialog({ onClose, systemToEdit }: EditSystemDialogProps) {
  const { mutateAsync, isPending, error, reset } = useUpdateSystem();

  return (
    <SystemFormDialog
      title="Edit System"
      initialValues={{
        name: systemToEdit.name,
        description: systemToEdit.description ?? "",
      }}
      isPending={isPending}
      error={error}
      resetError={reset}
      onSubmit={async (data) => {
        await mutateAsync({ id: systemToEdit.id, data });
      }}
      onClose={onClose}
    />
  );
}
