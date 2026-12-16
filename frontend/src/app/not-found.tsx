import Link from "next/link";

import { Button } from "@/components/ui/button";

export default function NotFound() {
  return (
    <div className="container flex min-h-[60vh] flex-col items-start justify-center py-16">
      <h1 className="display text-4xl">This page does not exist</h1>
      <p className="mt-4 max-w-prose text-ink-muted">
        Check the address, or start again from the home page. Results are kept for a limited time,
        so an old results link may have expired.
      </p>
      <Button asChild className="mt-8">
        <Link href="/">Go to the home page</Link>
      </Button>
    </div>
  );
}
