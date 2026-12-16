import * as React from "react";

import { cn } from "@/lib/utils";

/** Glass surface. `as` lets a panel be a section/article for document outline. */
export function Panel({
  as: Comp = "div",
  className,
  ...props
}: React.HTMLAttributes<HTMLElement> & { as?: "div" | "section" | "article" | "aside" }) {
  return <Comp className={cn("glass rounded-panel p-4 sm:p-6", className)} {...props} />;
}

export function PanelTitle({ className, ...props }: React.HTMLAttributes<HTMLHeadingElement>) {
  return <h2 className={cn("text-base font-semibold text-ink", className)} {...props} />;
}

export function Skeleton({ className, ...props }: React.HTMLAttributes<HTMLDivElement>) {
  return (
    <div
      aria-hidden="true"
      className={cn("animate-pulse rounded-control bg-ink/10", className)}
      {...props}
    />
  );
}
