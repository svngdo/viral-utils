import { type Ref, type SelectHTMLAttributes, useId } from "react";

type SelectProps = SelectHTMLAttributes<HTMLSelectElement> & {
  ref?: Ref<HTMLSelectElement>;
  label: string;
  error?: string;
};

export function Select({
  ref,
  id,
  label,
  error,
  className,
  children,
  ...props
}: SelectProps) {
  const generatedId = useId();
  const selectId = id ?? generatedId;

  return (
    <div className="space-y-1.5">
      <label htmlFor={selectId} className="block text-sm font-medium text-gray-700">
        {label}
      </label>

      <select
        {...props}
        ref={ref}
        id={selectId}
        className={[
          "w-full rounded-md border bg-white px-3 py-2 text-sm outline-none",
          "focus:ring-2 disabled:bg-gray-100",
          error
            ? "border-red-500 focus:border-red-500 focus:ring-red-100"
            : "border-gray-300 focus:border-gray-500 focus:ring-gray-200",
          className,
        ]
          .filter(Boolean)
          .join(" ")}
      >
        {children}
      </select>

      {error && (
        <p id={`${selectId}-error`} className="text-sm text-red-600">
          {error}
        </p>
      )}
    </div>
  );
}
