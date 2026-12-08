import { type ChangeEvent, useState } from "react";
import { Button } from "@/components/Button";
import {
  Dialog,
  DialogContent,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/Dialog";
import { ErrorText } from "@/components/ErrorText";
import { Input } from "@/components/Input";
import { Spinner } from "@/components/Spinner";
import { Textarea } from "@/components/Textarea";
import { DEFAULT_SYSTEM_FORM_ERRORS } from "@/pages/systems/constants";
import type {
  SystemFormData,
  SystemFormError,
  SystemFormValues,
} from "@/pages/systems/types";

// Shared modal form used by both CreateDialog and EditDialog.
type SystemFormDialogProps = {
  title: string;
  initialValues: SystemFormValues;
  isPending: boolean;
  error: Error | null;
  resetError: () => void;
  onSubmit: (data: SystemFormData) => Promise<void>;
  onClose: () => void;
};

function validateFormData(values: SystemFormValues): SystemFormError {
  return {
    name:
      values.name.trim().length < 2 ? "Name must be at least 2 characters" : "",
    description: "",
  };
}

function toPayload(values: SystemFormValues): SystemFormData {
  return {
    name: values.name.trim(),
    description: values.description.trim() || null,
  };
}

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
  const [formErrors, setFormErrors] = useState<SystemFormError>({
    ...DEFAULT_SYSTEM_FORM_ERRORS,
  });

  function handleChange(e: ChangeEvent<HTMLInputElement | HTMLTextAreaElement>) {
    const { name, value } = e.target;
    if (error) resetError();
    setFormValues((prev) => ({ ...prev, [name]: value }));
    setFormErrors((prev) => ({ ...prev, [name]: "" }));
  }

  async function handleSubmit(e: React.SubmitEvent<HTMLFormElement>) {
    e.preventDefault();
    if (isPending) return;

    const errors = validateFormData(formValues);
    setFormErrors(errors);

    if (Object.values(errors).some((msg) => msg !== "")) return;

    try {
      await onSubmit(toPayload(formValues));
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
