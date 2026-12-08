import { NavLink, Outlet } from "react-router";

const NAV_ITEMS = [
  { to: "/systems", label: "Systems" },
  { to: "/sources", label: "Sources" },
];

export function AppLayout() {
  return (
    <div className="min-h-screen bg-white text-gray-900">
      <nav className="flex items-center gap-4 border-b border-gray-200 px-3 py-2">
        <span className="font-semibold text-gray-900">Viral Utils</span>
        <div className="flex items-center gap-2">
          {NAV_ITEMS.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              className={({ isActive }) =>
                [
                  "rounded-md px-3 py-1.5 text-sm font-medium transition-colors",
                  isActive
                    ? "bg-gray-900 text-white"
                    : "text-gray-600 hover:bg-gray-100 hover:text-gray-900",
                ].join(" ")
              }
            >
              {item.label}
            </NavLink>
          ))}
        </div>
      </nav>
      <Outlet />
    </div>
  );
}
