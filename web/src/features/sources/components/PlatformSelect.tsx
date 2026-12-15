import { Select } from "@/components/ui/Select";
import { PLATFORM_LABELS, PLATFORMS } from "@/features/sources/constants";

export function PlatformSelect({
  label = "Platform",
  value,
  onChange,
  error,
  required,
}: {
  label?: string;
  value: string;
  onChange: (value: string) => void;
  error?: string;
  required?: boolean;
}) {
  return (
    <Select
      label={label}
      name="platform"
      required={required}
      error={error}
      value={value}
      onChange={(e) => onChange(e.target.value)}
    >
      <option value="">Select platform</option>
      {PLATFORMS.map((platform) => (
        <option key={platform} value={platform}>
          {PLATFORM_LABELS[platform]}
        </option>
      ))}
    </Select>
  );
}
