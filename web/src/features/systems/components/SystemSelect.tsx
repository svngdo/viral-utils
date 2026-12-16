import { Select } from "@/components/ui/Select";
import { useSystemOptions } from "@/features/systems/hooks";
import type { SelectOption } from "@/lib/types";

export function SystemSelect({
  label = "System",
  value,
  onChange,
  error,
  fallbackOption,
}: {
  label?: string;
  value: string;
  onChange: (value: string) => void;
  error?: string;
  fallbackOption?: SelectOption | null;
}) {
  const { data, isPending, isError } = useSystemOptions();
  const fetchedOptions = data ?? [];
  const options =
    fallbackOption && !fetchedOptions.some((o) => o.id === fallbackOption.id)
      ? [fallbackOption, ...fetchedOptions]
      : fetchedOptions;

  return (
    <Select
      label={label}
      error={error}
      value={value}
      onChange={(e) => onChange(e.target.value)}
      disabled={isPending || isError}
    >
      <option value="">
        {isPending ? "Loading..." : isError ? "Failed to load systems" : "No system"}
      </option>
      {options.map((option) => (
        <option key={option.id} value={option.id}>
          {option.name}
        </option>
      ))}
    </Select>
  );
}
