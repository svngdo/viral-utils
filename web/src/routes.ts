import { createBrowserRouter, redirect } from "react-router";
import { AppLayout } from "@/components/layout/AppLayout";
import { SourcesPage } from "@/features/sources";
import { SystemsPage } from "@/features/systems";

export const router = createBrowserRouter([
  {
    path: "/",
    Component: AppLayout,
    children: [
      { index: true, loader: () => redirect("/systems") },
      { path: "systems", Component: SystemsPage },
      { path: "sources", Component: SourcesPage },
    ],
  },
]);
