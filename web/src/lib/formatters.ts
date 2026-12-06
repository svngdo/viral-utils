type TimeUnit = {
  name: Intl.RelativeTimeFormatUnit;
  seconds: number;
};

const TIME_UNITS: TimeUnit[] = [
  { name: "year", seconds: 31536000 },
  { name: "month", seconds: 2592000 },
  { name: "day", seconds: 86400 },
  { name: "hour", seconds: 3600 },
  { name: "minute", seconds: 60 },
];

const RELATIVE_TIME_FORMATTER = new Intl.RelativeTimeFormat("en", {
  numeric: "auto",
});

export function timeAgo(value: Date | string | null | undefined): string {
  if (!value) {
    return "-";
  }

  const date = value instanceof Date ? value : new Date(value);

  if (Number.isNaN(date.getTime())) {
    return "-";
  }

  const seconds = Math.floor((Date.now() - date.getTime()) / 1000);

  for (const unit of TIME_UNITS) {
    const amount = Math.floor(Math.abs(seconds) / unit.seconds);

    if (amount >= 1) {
      return RELATIVE_TIME_FORMATTER.format(seconds < 0 ? amount : -amount, unit.name);
    }
  }

  return "just now";
}

export function formatDate(value: Date | string): string {
  const date = value instanceof Date ? value : new Date(value);

  if (Number.isNaN(date.getTime())) {
    return "-";
  }

  const year = date.getFullYear();
  const month = String(date.getMonth() + 1).padStart(2, "0");
  const day = String(date.getDate()).padStart(2, "0");

  return `${year}-${month}-${day}`;
}
