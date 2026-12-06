import { type ChangeEvent, type FormEvent, useState } from "react";
import { Button } from "@/components/ui/Button";
import {
  Dialog,
  DialogContent,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/Dialog";
import { ErrorText } from "@/components/ui/ErrorText";
import { Input } from "@/components/ui/Input";
import { Spinner } from "@/components/ui/Spinner";
import { Textarea } from "@/components/ui/Textarea";
import {
  type SystemFormData,
  type SystemFormError,
  type SystemFormValues,
  systemFormSchema,
} from "@/features/systems/schemas";
import { toFieldErrors } from "@/lib/zod";

type SystemFormDialogProps = {
  title: string;
  initialValues: SystemFormValues;
  isPending: boolean;
  error: Error | null;
  resetError: () => void;
  onSubmit: (data: SystemFormData) => Promise<void>;
  onClose: () => void;
};

export function SystemFormDialog({
  title,
  initialValues,
  isPending,
  error,
  resetError,
  onSubmit,
  onClose,
}: SystemFormDialogProps) {
  const [formValues, setFormValues] = useState<SystemFormValues>(initialValues);
  const [formErrors, setFormErrors] = useState<SystemFormError>({});

  function handleChange(e: ChangeEvent<HTMLInputElement | HTMLTextAreaElement>) {
    const name = e.target.name as keyof SystemFormValues;
    const { value } = e.target;
    if (error) resetError();
    setFormValues((prev) => ({ ...prev, [name]: value }));
    setFormErrors((prev) => ({ ...prev, [name]: undefined }));
  }

  async function handleSubmit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    if (isPending) return;

    const result = systemFormSchema.safeParse(formValues);
    if (!result.success) {
      setFormErrors(toFieldErrors(result.error));
      return;
    }

    try {
      await onSubmit(result.data);
      onClose();
    } catch {
      // Mutation error is displayed via the `error` prop; keep dialog open.
    }
  }

  return (
    <Dialog onClose={onClose} isBusy={isPending}>
      <form noValidate onSubmit={handleSubmit}>
        <DialogHeader>
          <DialogTitle>{title}</DialogTitle>
        </DialogHeader>

        <DialogContent>
          <fieldset className="space-y-4" disabled={isPending}>
            <Input
              label="Name"
              name="name"
              placeholder="Enter system name"
              required
              error={formErrors.name}
              value={formValues.name}
              onChange={handleChange}
            />
            <Textarea
              label="Description"
              name="description"
              placeholder="Enter system description"
              rows={3}
              error={formErrors.description}
              value={formValues.description}
              onChange={handleChange}
            />

            {isPending && <Spinner label="Saving system..." />}
            {error && <ErrorText message={error.message} />}
          </fieldset>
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
          <Button type="submit" disabled={isPending}>
            Save
          </Button>
        </DialogFooter>
      </form>
    </Dialog>
  );
}
