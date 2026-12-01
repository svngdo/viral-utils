type TimeUnit = {
  name: Intl.RelativeTimeFormatUnit;
  seconds: number;
};

export function timeAgo(value: Date | string | null | undefined): string {
  if (!value) {
    return "-";
  }

  const date = value instanceof Date ? value : new Date(value);

  if (Number.isNaN(date.getTime())) {
    return "-";
  }

  // Calculate how many seconds have passed
  const seconds = Math.floor((Date.now() - date.getTime()) / 1000);

  const units: TimeUnit[] = [
    { name: "year", seconds: 31536000 },
    { name: "month", seconds: 2592000 },
    { name: "day", seconds: 86400 },
    { name: "hour", seconds: 3600 },
    { name: "minute", seconds: 60 },
  ];

  // Creates a formatter that converts time differences into readable text.
  // "en" means English
  // numeric: "auto" uses words like "yesterday" instead of "1 day ago"
  const formatter = new Intl.RelativeTimeFormat("en", { numeric: "auto" });

  // Check each time unit, starting from the biggest (year -> minute).
  for (const unit of units) {
    // Calculate how many whole units have passed
    // Example: 7200 seconds / 3600 = 2 hours
    const amount = Math.floor(Math.abs(seconds) / unit.seconds);

    // If at least one whole unit has passed, format and return it.
    if (amount >= 1) {
      return formatter.format(
        seconds < 0 ? amount : -amount, // Negative = past, positive = future
        unit.name,
      );
    }
  }

  return "just now";
}

export function formatDateTime(value: Date | string): string {
  const date = value instanceof Date ? value : new Date(value);

  if (Number.isNaN(date.getTime())) {
    return "-";
  }

  const year = date.getFullYear();
  const month = String(date.getMonth() + 1).padStart(2, "0");
  const day = String(date.getDate()).padStart(2, "0");

  return `${year}-${month}-${day}`;
}
