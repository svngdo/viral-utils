import { createBrowserRouter } from "react-router";
import { SourcesPage } from "@/pages/sources/SourcesPage";
import { SystemsPage } from "@/pages/systems/SystemsPage";

export const router = createBrowserRouter([
  {
    path: "/systems",
    children: [{ index: true, Component: SystemsPage }],
  },
  {
    path: "/sources",
    children: [{ index: true, Component: SourcesPage }],
  },
]);
