import { Button } from "@/components/ui/Button";
import {
  Dialog,
  DialogContent,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/Dialog";
import { ErrorText } from "@/components/ui/ErrorText";
import { Spinner } from "@/components/ui/Spinner";
import { useDeleteSystems } from "@/features/systems/hooks";

type DeleteDialogProps = {
  idsToDelete: string[];
  onClose: () => void;
  onDeleted?: (deletedCount: number) => void;
};

export function DeleteSystemsDialog({
  idsToDelete,
  onClose,
  onDeleted,
}: DeleteDialogProps) {
  const { mutateAsync, isPending, error } = useDeleteSystems();

  async function handleSubmit(e: React.SubmitEvent<HTMLFormElement>) {
    e.preventDefault();
    try {
      await mutateAsync({ ids: idsToDelete });
      onDeleted?.(idsToDelete.length);
      onClose();
    } catch {
      // Keep the dialog open on error
    }
  }

  return (
    <Dialog onClose={onClose} isBusy={isPending}>
      <form noValidate onSubmit={handleSubmit}>
        {/* Header */}
        <DialogHeader>
          <DialogTitle>Delete Confirmation</DialogTitle>
        </DialogHeader>

        {/* Content */}
        <DialogContent>
          <div className="space-y-4">
            <p>
              Are you sure you want to delete{" "}
              <strong>
                {idsToDelete.length} {idsToDelete.length === 1 ? "system" : "systems"}
              </strong>
              ?
            </p>
            <p className="text-red-600 text-sm">
              Warning: deleting a system will permanently delete all sources and videos
              linked to it.
            </p>
            {isPending && <Spinner label="Deleting systems..." />}
            {error && <ErrorText message={error.message} />}
          </div>
        </DialogContent>

        {/* Footer */}
        <DialogFooter>
          <Button type="button" onClick={onClose} disabled={isPending}>
            Cancel
          </Button>
          <Button type="submit" disabled={isPending}>
            OK
          </Button>
        </DialogFooter>
      </form>
    </Dialog>
  );
}
