import { useSystemOptions } from "@/pages/systems/hooks";

export function SystemSelect({
  value,
  onChange,
}: {
  value: string;
  onChange: (value: string) => void;
}) {
  const { data: options = [], isPending, isError } = useSystemOptions();

  return (
    <select
      value={value}
      onChange={(e) => onChange(e.target.value)}
      disabled={isPending || isError}
    >
      <option value="">{isPending ? "Loading..." : "Select a system"}</option>
      {options.map((option) => (
        <option key={option.id} value={option.id}>
          {option.name}
        </option>
      ))}
    </select>
  );
}
