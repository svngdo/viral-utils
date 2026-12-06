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
import { PlatformSelect } from "@/features/sources/components/PlatformSelect";
import {
  type SourceFormData,
  type SourceFormError,
  type SourceFormValues,
  sourceFormSchema,
} from "@/features/sources/schemas";
import { SystemSelect } from "@/features/systems";
import { toFieldErrors } from "@/lib/zod";

type SourceFormDialogProps = {
  title: string;
  initialValues: SourceFormValues;
  isPending: boolean;
  error: Error | null;
  resetError: () => void;
  onSubmit: (data: SourceFormData) => Promise<void>;
  onClose: () => void;
};

export function SourceFormDialog({
  title,
  initialValues,
  isPending,
  error,
  resetError,
  onSubmit,
  onClose,
}: SourceFormDialogProps) {
  const [formValues, setFormValues] = useState<SourceFormValues>(initialValues);
  const [formErrors, setFormErrors] = useState<SourceFormError>({});

  function updateField(name: keyof SourceFormValues, value: string) {
    if (error) resetError();
    setFormValues((prev) => ({ ...prev, [name]: value }));
    setFormErrors((prev) => ({ ...prev, [name]: undefined }));
  }

  function handleChange(e: ChangeEvent<HTMLInputElement | HTMLTextAreaElement>) {
    updateField(e.target.name as keyof SourceFormValues, e.target.value);
  }

  async function handleSubmit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    if (isPending) return;

    const result = sourceFormSchema.safeParse(formValues);
    if (!result.success) {
      setFormErrors(toFieldErrors(result.error));
      return;
    }

    try {
      await onSubmit(result.data);
      onClose();
    } catch {
      // Mutation error is displayed via the `error` prop; keep dialog open for edits.
    }
  }

  return (
    <Dialog onClose={onClose} isBusy={isPending}>
      <form noValidate onSubmit={handleSubmit}>
        <DialogHeader>
          <DialogTitle>{title}</DialogTitle>
        </DialogHeader>

        <DialogContent>
          <fieldset className="space-y-3" disabled={isPending}>
            <SystemSelect
              value={formValues.systemId}
              onChange={(value) => updateField("systemId", value)}
              error={formErrors.systemId}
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

            <Input
              label="URL"
              name="url"
              type="url"
              placeholder="https://..."
              error={formErrors.url}
              value={formValues.url}
              onChange={handleChange}
            />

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
              rows={2}
              error={formErrors.note}
              value={formValues.note}
              onChange={handleChange}
            />

            {isPending && <Spinner label="Saving source..." />}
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
