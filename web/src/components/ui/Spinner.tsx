type SpinnerProps = {
  label?: string;
  size?: "sm" | "md" | "lg";
};

export function Spinner({ label = "Loading...", size = "md" }: SpinnerProps) {
  const sizes = {
    sm: "h-4 w-4 border-2",
    md: "h-6 w-6 border-2",
    lg: "h-8 w-8 border-[3px]",
  };

  return (
    <div className="flex items-center justify-center gap-2 py-6">
      <div
        className={[
          "animate-spin rounded-full border-gray-300 border-t-blue-500",
          sizes[size],
        ].join(" ")}
      />
      <span>{label}</span>
    </div>
  );
}
