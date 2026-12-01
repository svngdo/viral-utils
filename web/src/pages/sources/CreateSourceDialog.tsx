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
import {
  DEFAULT_SOURCE_FORM_DATA,
  DEFAULT_SOURCE_FORM_ERRORS,
} from "@/pages/sources/constants";
import { useCreateSource } from "@/pages/sources/hooks";
import type { SourceFormData, SourceFormError } from "@/pages/sources/types";
import { SystemSelect } from "@/pages/systems/SystemSelect";
import type {} from "@/pages/systems/types";

export function CreateSourceDialog({ onClose }: { onClose: () => void }) {
  const [systemId, setSystemId] = useState<string | null>(null);

  const [formData, setFormData] = useState<SourceFormData>({
    ...DEFAULT_SOURCE_FORM_DATA,
  });
  const [formErrors, setFormErrors] = useState<SourceFormError>({
    ...DEFAULT_SOURCE_FORM_ERRORS,
  });

  const { mutateAsync, isPending, error, reset } = useCreateSource();

  function handleChange(e: ChangeEvent<HTMLInputElement | HTMLTextAreaElement>) {
    const name = e.target.name;
    const value = e.target.value;

    if (error) reset();
    setFormData((prev) => ({ ...prev, [name]: value }));

    setFormErrors((prev) => ({ ...prev, [name]: "" }));
  }

  function validateFormData(data: SourceFormData): SourceFormError {
    return {
      externalId: data.externalId.trim().length < 0 ? "External ID could not be empty" : "",
      systemId: data.systemId === "" ? "Please select "
      name: data.name.trim().length < 2 ? "Name must be at least 2 characters" : "",
      description: "",
    };
  }

  async function handleSubmit(e: React.SubmitEvent<HTMLFormElement>) {
    // e.preventDefault();
    // if (isPending) return;
    // const errors = validateFormData(formData);
    // setFormErrors(errors);
    // const hasError = Object.values(errors).some((value) => value !== "");
    // if (hasError) return;
    // try {
    //   await mutateAsync({
    //     name: formData.name.trim(),
    //     description: formData.description.trim(),
    //   });
    //   onClose();
    // } catch {
    //   // The error is show via `error` from useCreateSystem; dialog stays open
    // }
  }

  return (
    <Dialog onClose={onClose} isBusy={isPending}>
      <form noValidate onSubmit={handleSubmit}>
        {/* Header */}
        <DialogHeader>
          <DialogTitle>Create Source</DialogTitle>
        </DialogHeader>

        {/* Content */}
        <DialogContent>
          <fieldset className="space-y-4" disabled={isPending}>
            <SystemSelect value={String(systemId)} onChange={setSystemId} />

            {/* id: string;
  systemId: string;
  platform: string;
  externalId: string;
  nameOriginal: string;
  nameTranslated: string;
  url: string;
  topic: string;
  niche: string;
  note: string;
  lastFetched: string;
  createdAt: string;
  updatedAt: string; */}

            <Input
              label="Name"
              name="name"
              placeholder="Enter system name"
              required
              error={formErrors.name}
              value={formData.name}
              onChange={handleChange}
            />
            <Textarea
              label="Description"
              name="description"
              placeholder="Enter system description"
              rows={3}
              value={formData.description}
              onChange={handleChange}
            />

            {isPending && <Spinner label="Saving system..." />}
            {error && <ErrorText message={error.message} />}
          </fieldset>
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
