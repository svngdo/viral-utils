type ErrorTextProps = {
  message: string;
};
export function ErrorText({ message = "" }: ErrorTextProps) {
  return <p className="text-red-600 text-sm">{message}</p>;
}
