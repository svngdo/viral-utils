import { Select } from "@/components/ui/Select";
import { useSystemOptions } from "@/features/systems/hooks";

type SystemSelectProps = {
  label?: string;
  value: string;
  onChange: (value: string) => void;
  error?: string;
};

export function SystemSelect({
  label = "System",
  value,
  onChange,
  error,
}: SystemSelectProps) {
  const { data: options = [], isPending, isError } = useSystemOptions();

  return (
    <Select
      label={label}
      name="systemId"
      value={value}
      onChange={(e) => onChange(e.target.value)}
      disabled={isPending || isError}
      error={error}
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
