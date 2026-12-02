import { createBrowserRouter, redirect } from "react-router";
import { AppLayout } from "@/components/AppLayout";
import { SourcesPage } from "@/pages/sources/SourcesPage";
import { SystemsPage } from "@/pages/systems/SystemsPage";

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
