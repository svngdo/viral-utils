import type { FormEvent, ReactNode } from "react";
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

type ConfirmDeleteDialogProps = {
  title?: string;
  description: ReactNode;
  deletingLabel?: string;
  isPending: boolean;
  error: Error | null;
  onConfirm: () => Promise<void>;
  onClose: () => void;
};

export function ConfirmDeleteDialog({
  title = "Delete Confirmation",
  description,
  deletingLabel = "Deleting...",
  isPending,
  error,
  onConfirm,
  onClose,
}: ConfirmDeleteDialogProps) {
  async function handleSubmit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    if (isPending) return;
    try {
      await onConfirm();
      onClose();
    } catch {
      // Keep the dialog open on error
    }
  }

  return (
    <Dialog onClose={onClose} isBusy={isPending}>
      <form noValidate onSubmit={handleSubmit}>
        <DialogHeader>
          <DialogTitle>{title}</DialogTitle>
        </DialogHeader>

        <DialogContent>
          <div className="space-y-4">
            <div className="text-sm text-gray-700">{description}</div>
            {isPending && <Spinner label={deletingLabel} />}
            {error && <ErrorText message={error.message} />}
          </div>
        </DialogContent>

        <DialogFooter>
          <Button
            type="button"
            variant="outline"
            onClick={onClose}
            disabled={isPending}
          >
            Cancel
          </Button>
          <Button type="submit" variant="destructive" disabled={isPending}>
            Delete
          </Button>
        </DialogFooter>
      </form>
    </Dialog>
  );
}
