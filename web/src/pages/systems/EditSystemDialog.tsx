import { useUpdateSystem } from "@/pages/systems/hooks";
import { SystemFormDialog } from "@/pages/systems/SystemFormDialog";
import type { System } from "@/pages/systems/types";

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
