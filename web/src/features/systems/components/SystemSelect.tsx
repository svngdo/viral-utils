import { useId } from "react";
import { useSystemOptions } from "@/features/systems/hooks";

export function SystemSelect({
  label = "System",
  value,
  onChange,
  error,
}: {
  label?: string;
  value: string;
  onChange: (value: string) => void;
  error?: string;
}) {
  const selectId = useId();
  const { data: options = [], isPending, isError } = useSystemOptions();

  return (
    <div className="space-y-1.5">
      <label htmlFor={selectId} className="block text-sm font-medium text-gray-700">
        {label}
      </label>

      <select
        id={selectId}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        disabled={isPending || isError}
        className={[
          "w-full rounded-md border bg-white px-3 py-2 text-sm outline-none",
          "focus:ring-2 disabled:bg-gray-100",
          error
            ? "border-red-500 focus:border-red-500 focus:ring-red-100"
            : "border-gray-300 focus:border-gray-500 focus:ring-gray-200",
        ].join(" ")}
      >
        <option value="">
          {isPending ? "Loading..." : isError ? "Failed to load systems" : "No system"}
        </option>
        {options.map((option) => (
          <option key={option.id} value={option.id}>
            {option.name}
          </option>
        ))}
      </select>

      {error && (
        <p id={`${selectId}-error`} className="text-sm text-red-600">
          {error}
        </p>
      )}
    </div>
  );
}
