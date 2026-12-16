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
  willEmptyPage?: boolean;
  onClose: () => void;
  onDeleted?: (deletedCount: number) => void;
};

export function DeleteSystemsDialog({
  idsToDelete,
  willEmptyPage = false,
  onClose,
  onDeleted,
}: DeleteDialogProps) {
  const { mutateAsync, isPending, error } = useDeleteSystems();

  async function handleSubmit(e: React.SubmitEvent<HTMLFormElement>) {
    e.preventDefault();
    try {
      await mutateAsync({ ids: idsToDelete, refetch: !willEmptyPage });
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
              Delete {idsToDelete.length}{" "}
              {idsToDelete.length === 1 ? "system" : "systems"}?
            </p>
            <p className="text-sm text-red-600">
              Warning: this will also permanently delete all sources and videos assigned
              to {idsToDelete.length === 1 ? "this system" : "these systems"}.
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
