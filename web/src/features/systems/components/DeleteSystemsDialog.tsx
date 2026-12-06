import { ConfirmDeleteDialog } from "@/components/ui/ConfirmDeleteDialog";
import { useDeleteSystems } from "@/features/systems/hooks";

type DeleteSystemsDialogProps = {
  idsToDelete: string[];
  onClose: () => void;
  onDeleted?: () => void;
};

export function DeleteSystemsDialog({
  idsToDelete,
  onClose,
  onDeleted,
}: DeleteSystemsDialogProps) {
  const { mutateAsync, isPending, error } = useDeleteSystems();
  const count = idsToDelete.length;

  return (
    <ConfirmDeleteDialog
      title="Delete Systems"
      description={
        <p>
          Are you sure you want to delete{" "}
          <strong>
            {count} {count === 1 ? "system" : "systems"}
          </strong>
          ? Any sources assigned to {count === 1 ? "this system" : "these systems"} will
          be unassigned (not deleted).
        </p>
      }
      deletingLabel="Deleting systems..."
      isPending={isPending}
      error={error}
      onConfirm={async () => {
        await mutateAsync({ ids: idsToDelete });
        onDeleted?.();
      }}
      onClose={onClose}
    />
  );
}
