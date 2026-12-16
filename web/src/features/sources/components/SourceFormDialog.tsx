import { type ChangeEvent, useState } from "react";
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
import { PlatformSelect } from "@/features/sources/components/PlatformSelect";
import {
  type SourceFormData,
  type SourceFormErrors,
  type SourceFormValues,
  sourceFormSchema,
} from "@/features/sources/schemas";
import { SystemSelect } from "@/features/systems";
import { ApiError } from "@/lib/api";
import type { SelectOption } from "@/lib/types";
import { toFieldErrors } from "@/lib/zod";

// Shared modal form used by both CreateSourceDialog and EditSourceDialog.
// The parent provides initial field values and the mutation state/submit handler.
type SourceFormDialogProps = {
  title: string;
  initialValues: SourceFormValues;
  fallbackSystemOption?: SelectOption | null;
  isPending: boolean;
  error: Error | null;
  resetError: () => void;
  onSubmit: (data: SourceFormData) => Promise<void>;
  onClose: () => void;
};

export function SourceFormDialog({
  title,
  initialValues,
  fallbackSystemOption,
  isPending,
  error,
  resetError,
  onSubmit,
  onClose,
}: SourceFormDialogProps) {
  // Keep all inputs as strings so React inputs remain controlled.
  const [formValues, setFormValues] = useState<SourceFormValues>(initialValues);
  const [formErrors, setFormErrors] = useState<SourceFormErrors>({});

  function updateField(name: keyof SourceFormValues, value: string) {
    // Clear previous server error as soon as the user edits any field.
    if (error) resetError();
    setFormValues((prev) => ({ ...prev, [name]: value }));
    setFormErrors((prev) => ({ ...prev, [name]: undefined }));
  }

  function handleChange(e: ChangeEvent<HTMLInputElement | HTMLTextAreaElement>) {
    updateField(e.target.name as keyof SourceFormValues, e.target.value);
  }

  async function handleSubmit(e: React.SubmitEvent<HTMLFormElement>) {
    e.preventDefault();
    // Guard against double submits while a request is in flight.
    if (isPending) return;

    const result = sourceFormSchema.safeParse(formValues);
    if (!result.success) {
      setFormErrors(toFieldErrors(result.error));
      return;
    }

    setFormErrors({});

    try {
      await onSubmit(result.data);
      onClose();
    } catch (err) {
      if (err instanceof ApiError && err.fields) {
        setFormErrors(err.fields);
      }
      // Mutation error is displayed via the `error` prop; keep dialog open for edits.
    }
  }

  return (
    // `isBusy` prevents closing via Esc or backdrop while saving.
    <Dialog onClose={onClose} isBusy={isPending}>
      {/* `noValidate` disables native browser tooltips so custom field errors render instead. */}
      <form noValidate onSubmit={handleSubmit}>
        <DialogHeader>
          <DialogTitle>{title}</DialogTitle>
        </DialogHeader>

        <DialogContent>
          {/* Disabling the fieldset disables all nested inputs during submission. */}
          <fieldset className="space-y-3" disabled={isPending}>
            <SystemSelect
              value={formValues.systemId}
              onChange={(value) => updateField("systemId", value)}
              error={formErrors.systemId}
              fallbackOption={fallbackSystemOption}
            />

            <div className="grid grid-cols-2 gap-3">
              <PlatformSelect
                required
                error={formErrors.platform}
                value={formValues.platform}
                onChange={(value) => updateField("platform", value)}
              />
              <Input
                label="External ID"
                name="externalId"
                placeholder="Enter external ID"
                required
                error={formErrors.externalId}
                value={formValues.externalId}
                onChange={handleChange}
              />
            </div>

            <div className="grid grid-cols-2 gap-3">
              <Input
                label="Original Name"
                name="nameOriginal"
                placeholder="Enter original name"
                error={formErrors.nameOriginal}
                value={formValues.nameOriginal}
                onChange={handleChange}
              />
              <Input
                label="Translated Name"
                name="nameTranslated"
                placeholder="Enter translated name"
                error={formErrors.nameTranslated}
                value={formValues.nameTranslated}
                onChange={handleChange}
              />
            </div>

            <div className="grid grid-cols-2 gap-3">
              <Input
                label="Topic"
                name="topic"
                placeholder="Enter topic"
                error={formErrors.topic}
                value={formValues.topic}
                onChange={handleChange}
              />
              <Input
                label="Niche"
                name="niche"
                placeholder="Enter niche"
                error={formErrors.niche}
                value={formValues.niche}
                onChange={handleChange}
              />
            </div>

            <Textarea
              label="Note"
              name="note"
              placeholder="Enter note"
              rows={4}
              error={formErrors.note}
              value={formValues.note}
              onChange={handleChange}
            />

            {isPending && <Spinner label="Saving source..." />}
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
