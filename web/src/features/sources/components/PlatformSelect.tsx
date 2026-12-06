import { useId } from "react";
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
  const selectId = useId();

  return (
    <div className="space-y-1.5">
      <label htmlFor={selectId} className="block font-medium text-gray-700 text-sm">
        {label}
      </label>

      <select
        id={selectId}
        name="platform"
        required={required}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        className={[
          "w-full rounded-md border bg-white px-3 py-2 text-sm outline-none",
          "focus:ring-2 disabled:bg-gray-100",
          error
            ? "border-red-500 focus:border-red-500 focus:ring-red-100"
            : "border-gray-300 focus:border-gray-500 focus:ring-gray-200",
        ].join(" ")}
      >
        <option value="">Select platform</option>
        {PLATFORMS.map((platform) => (
          <option key={platform} value={platform}>
            {PLATFORM_LABELS[platform]}
          </option>
        ))}
      </select>

      {error && (
        <p id={`${selectId}-error`} className="text-red-600 text-sm">
          {error}
        </p>
      )}
    </div>
  );
}
