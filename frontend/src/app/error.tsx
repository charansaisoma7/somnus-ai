"use client";

import Link from "next/link";
import { useEffect } from "react";

import { Button } from "@/components/ui/button";

export default function ErrorPage({
  error,
  reset,
}: {
  error: Error & { digest?: string };
  reset: () => void;
}) {
  useEffect(() => {
    console.error(error);
  }, [error]);
  return (
    <div className="container flex min-h-[60vh] flex-col items-start justify-center py-16">
      <h1 className="display text-4xl">This page failed to load</h1>
      <p className="mt-4 max-w-prose text-ink-muted">
        Something in the page broke while it was rendering. Try again; if it keeps happening, reload
        the browser tab.
      </p>
      <div className="mt-8 flex flex-wrap gap-3">
        <Button onClick={reset}>Try again</Button>
        <Button asChild variant="secondary">
          <Link href="/">Go to the home page</Link>
        </Button>
      </div>
    </div>
  );
}
