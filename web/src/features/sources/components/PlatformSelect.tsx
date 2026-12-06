import { Select } from "@/components/ui/Select";
import { PLATFORM_LABELS, PLATFORMS } from "@/features/sources/constants";

type PlatformSelectProps = {
  label?: string;
  value: string;
  onChange: (value: string) => void;
  error?: string;
  required?: boolean;
};

export function PlatformSelect({
  label = "Platform",
  value,
  onChange,
  error,
  required,
}: PlatformSelectProps) {
  return (
    <Select
      label={label}
      name="platform"
      required={required}
      value={value}
      onChange={(e) => onChange(e.target.value)}
      error={error}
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
