import {
  createBrowserRouter,
  isRouteErrorResponse,
  Link,
  redirect,
  useRouteError,
} from "react-router";
import { AppLayout } from "@/components/layout/AppLayout";
import { SourcesPage } from "@/features/sources";
import { SystemsPage } from "@/features/systems";

function RouteErrorBoundary() {
  const error = useRouteError();
  const message = isRouteErrorResponse(error)
    ? `${error.status} ${error.statusText}`
    : error instanceof Error
      ? error.message
      : "An unexpected error occurred.";

  return (
    <div className="flex min-h-screen flex-col items-center justify-center gap-3 p-6 text-center">
      <h1 className="text-2xl font-bold text-gray-900">Something went wrong</h1>
      <p className="text-sm text-gray-600">{message}</p>
      <Link
        to="/systems"
        className="rounded-md bg-gray-900 px-3 py-2 text-sm font-medium text-white hover:bg-gray-700"
      >
        Back to Systems
      </Link>
    </div>
  );
}

function NotFoundPage() {
  return (
    <div className="flex flex-col items-center justify-center gap-3 p-12 text-center">
      <h1 className="text-2xl font-bold text-gray-900">Page not found</h1>
      <p className="text-sm text-gray-600">The page you requested does not exist.</p>
      <Link
        to="/systems"
        className="rounded-md bg-gray-900 px-3 py-2 text-sm font-medium text-white hover:bg-gray-700"
      >
        Go to Systems
      </Link>
    </div>
  );
}

export const router = createBrowserRouter([
  {
    path: "/",
    Component: AppLayout,
    ErrorBoundary: RouteErrorBoundary,
    children: [
      { index: true, loader: () => redirect("/systems") },
      { path: "systems", Component: SystemsPage },
      { path: "sources", Component: SourcesPage },
      { path: "*", Component: NotFoundPage },
    ],
  },
]);
