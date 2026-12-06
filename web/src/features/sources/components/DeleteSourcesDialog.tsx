import { ConfirmDeleteDialog } from "@/components/ui/ConfirmDeleteDialog";
import { useDeleteSources } from "@/features/sources/hooks";

type DeleteSourcesDialogProps = {
  idsToDelete: string[];
  onClose: () => void;
  onDeleted?: () => void;
};

export function DeleteSourcesDialog({
  idsToDelete,
  onClose,
  onDeleted,
}: DeleteSourcesDialogProps) {
  const { mutateAsync, isPending, error } = useDeleteSources();
  const count = idsToDelete.length;

  return (
    <ConfirmDeleteDialog
      title="Delete Sources"
      description={
        <p>
          Are you sure you want to delete{" "}
          <strong>
            {count} {count === 1 ? "source" : "sources"}
          </strong>
          ? Any videos belonging to {count === 1 ? "this source" : "these sources"} will
          also be permanently deleted.
        </p>
      }
      deletingLabel="Deleting sources..."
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
