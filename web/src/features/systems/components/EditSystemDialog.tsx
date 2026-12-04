import { SystemFormDialog } from "@/features/systems/components/SystemFormDialog";
import { useUpdateSystem } from "@/features/systems/hooks";
import type { System } from "@/features/systems/schemas";

type EditDialogProps = {
  onClose: () => void;
  systemToEdit: System;
};

export function EditSystemDialog({ onClose, systemToEdit }: EditDialogProps) {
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
