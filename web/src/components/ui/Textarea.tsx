import { type Ref, type TextareaHTMLAttributes, useId } from "react";

type TextareaProps = TextareaHTMLAttributes<HTMLTextAreaElement> & {
  ref?: Ref<HTMLTextAreaElement>;
  label: string;
  error?: string;
};

export function Textarea({
  ref,
  id,
  label,
  rows,
  error,
  className,
  ...props
}: TextareaProps) {
  const generatedId = useId();
  const textareaId = id ?? generatedId;

  return (
    <div className="space-y-1.5">
      <label htmlFor={textareaId} className="block font-medium text-gray-700 text-sm">
        {label}
      </label>

      <textarea
        {...props}
        ref={ref}
        id={textareaId}
        rows={rows}
        aria-invalid={error ? true : undefined}
        aria-describedby={error ? `${textareaId}-error` : undefined}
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
        <p id={`${textareaId}-error`} className="text-red-600 text-sm">
          {error}
        </p>
      )}
    </div>
  );
}
