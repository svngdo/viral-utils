type SearchInputProps = {
  value: string;
  onChange: (value: string) => void;
  placeholder?: string;
};

export function SearchInput({
  value,
  onChange,
  placeholder = "Enter search...",
}: SearchInputProps) {
  return (
    <input
      type="search"
      placeholder={placeholder}
      className="rounded-md border px-3 py-2 text-sm font-medium"
      value={value}
      onChange={(e) => onChange(e.target.value)}
    />
  );
}
