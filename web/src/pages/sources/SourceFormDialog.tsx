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
import { DEFAULT_SOURCE_FORM_ERRORS } from "@/pages/sources/constants";
import type {
  SourceFormData,
  SourceFormError,
  SourceFormValues,
} from "@/pages/sources/types";
import { SystemSelect } from "@/pages/systems/SystemSelect";

// Shared modal form used by both CreateSourceDialog and EditSourceDialog.
// The parent provides initial field values and the mutation state/submit handler.
type SourceFormDialogProps = {
  title: string;
  initialValues: SourceFormValues;
  isPending: boolean;
  error: Error | null;
  resetError: () => void;
  onSubmit: (data: SourceFormData) => Promise<void>;
  onClose: () => void;
};

// Validates required fields client-side before sending the request.
// Returns an error map matching SourceFormValues keys ("" means valid).
function validateFormData(values: SourceFormValues): SourceFormError {
  return {
    ...DEFAULT_SOURCE_FORM_ERRORS,
    platform: values.platform.trim() ? "" : "Platform is required",
    externalId: values.externalId.trim() ? "" : "External ID is required",
  };
}

// Converts controlled string inputs ("" for empty) into the API payload,
// trimming whitespace and normalizing empty optional fields to `null`.
function toPayload(values: SourceFormValues): SourceFormData {
  const optional = (value: string) => value.trim() || null;

  return {
    systemId: optional(values.systemId),
    platform: values.platform.trim(),
    externalId: values.externalId.trim(),
    nameOriginal: optional(values.nameOriginal),
    nameTranslated: optional(values.nameTranslated),
    topic: optional(values.topic),
    niche: optional(values.niche),
    note: optional(values.note),
  };
}

export function SourceFormDialog({
  title,
  initialValues,
  isPending,
  error,
  resetError,
  onSubmit,
  onClose,
}: SourceFormDialogProps) {
  // Keep all inputs as strings so React inputs remain controlled.
  const [formValues, setFormValues] = useState<SourceFormValues>(initialValues);
  const [formErrors, setFormErrors] = useState<SourceFormError>({
    ...DEFAULT_SOURCE_FORM_ERRORS,
  });

  function updateField(name: keyof SourceFormValues, value: string) {
    // Clear previous server error as soon as the user edits any field.
    if (error) resetError();
    setFormValues((prev) => ({ ...prev, [name]: value }));
    setFormErrors((prev) => ({ ...prev, [name]: "" }));
  }

  function handleChange(e: ChangeEvent<HTMLInputElement | HTMLTextAreaElement>) {
    updateField(e.target.name as keyof SourceFormValues, e.target.value);
  }

  async function handleSubmit(e: React.SubmitEvent<HTMLFormElement>) {
    e.preventDefault();
    // Guard against double submits while a request is in flight.
    if (isPending) return;

    const errors = validateFormData(formValues);
    setFormErrors(errors);

    if (Object.values(errors).some((msg) => msg !== "")) return;

    try {
      await onSubmit(toPayload(formValues));
      onClose();
    } catch {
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
            />

            <div className="grid grid-cols-2 gap-3">
              <Input
                label="Platform"
                name="platform"
                placeholder="e.g. douyin"
                required
                error={formErrors.platform}
                value={formValues.platform}
                onChange={handleChange}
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
                value={formValues.nameOriginal}
                onChange={handleChange}
              />
              <Input
                label="Translated Name"
                name="nameTranslated"
                placeholder="Enter translated name"
                value={formValues.nameTranslated}
                onChange={handleChange}
              />
            </div>

            <div className="grid grid-cols-2 gap-3">
              <Input
                label="Topic"
                name="topic"
                placeholder="Enter topic"
                value={formValues.topic}
                onChange={handleChange}
              />
              <Input
                label="Niche"
                name="niche"
                placeholder="Enter niche"
                value={formValues.niche}
                onChange={handleChange}
              />
            </div>

            <Textarea
              label="Note"
              name="note"
              placeholder="Enter note"
              rows={2}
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
