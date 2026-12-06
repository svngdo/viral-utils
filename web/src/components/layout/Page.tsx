import type { ReactNode } from "react";
import { cn } from "@/lib/cn";

export function Page({
  className,
  children,
}: {
  className?: string;
  children: ReactNode;
}) {
  return (
    <main className={cn("flex w-full flex-col gap-3 p-3", className)}>{children}</main>
  );
}

export function PageHeader({ children }: { children: ReactNode }) {
  return (
    <header className="flex items-center justify-between gap-3">{children}</header>
  );
}

export function PageTitle({ children }: { children: ReactNode }) {
  return <h1 className="text-2xl font-bold">{children}</h1>;
}

export function PageActions({ children }: { children: ReactNode }) {
  return <div className="flex items-center gap-2">{children}</div>;
}

export function PageContent({
  className,
  children,
}: {
  className?: string;
  children: ReactNode;
}) {
  return <div className={cn("flex flex-col gap-3", className)}>{children}</div>;
}
