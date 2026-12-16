import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

/**
 * Theme colour as an inline style value. SVG charts use this instead of
 * Tailwind fill/stroke classes so PNG/PDF export keeps the colours.
 */
export function tone(name: string, alpha = 1): string {
  return `rgb(var(--${name}) / ${alpha})`;
}
