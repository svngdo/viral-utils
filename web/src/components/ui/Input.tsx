import { type InputHTMLAttributes, type Ref, useId } from "react";

type InputProps = InputHTMLAttributes<HTMLInputElement> & {
  ref?: Ref<HTMLInputElement>;
  label: string;
  error?: string;
};

export function Input({ ref, id, label, error, className, ...props }: InputProps) {
  const generatedId = useId();
  const inputId = id ?? generatedId;

  return (
    <div className="space-y-1.5">
      <label htmlFor={inputId} className="block font-medium text-gray-700 text-sm">
        {label}
      </label>

      <input
        {...props}
        ref={ref}
        id={inputId}
        aria-invalid={error ? true : undefined}
        aria-describedby={error ? `${inputId}-error` : undefined}
        className={[
          "w-full rounded-md border bg-white px-3 py-2 text-sm outline-none",
          "placeholder:text-gray-400 focus:ring-2",
          error
            ? "border-red-500 focus:border-red-500 focus:ring-red-100"
            : "border-gray-300 focus:border-gray-500 focus:ring-gray-200",
          className,
        ]
          .filter(Boolean)
          .join(" ")}
      />

      {error && (
        <p id={`${inputId}-error`} className="text-red-600 text-sm">
          {error}
        </p>
      )}
    </div>
  );
}
