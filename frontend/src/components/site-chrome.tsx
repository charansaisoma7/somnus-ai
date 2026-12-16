import Link from "next/link";

import { ThemeToggle } from "@/components/theme";

const REPO_URL = process.env.NEXT_PUBLIC_REPO_URL;

export function SiteHeader() {
  return (
    <header className="container flex h-16 items-center justify-between gap-4">
      <Link href="/" className="display text-xl text-ink" aria-label="SomnusAI home">
        Somnus<span className="text-ink-muted">AI</span>
      </Link>
      <nav aria-label="Main" className="flex items-center gap-1 text-sm">
        <Link
          href="/model"
          className="rounded-control px-3 py-2 text-ink-muted hover:bg-ink/10 hover:text-ink"
        >
          The model
        </Link>
        {REPO_URL && (
          <a
            href={REPO_URL}
            className="hidden rounded-control px-3 py-2 text-ink-muted hover:bg-ink/10 hover:text-ink sm:inline-block"
          >
            Source code
          </a>
        )}
        <ThemeToggle />
      </nav>
    </header>
  );
}

export function SiteFooter() {
  return (
    <footer className="container mt-24 border-t border-line/10 py-8 text-sm text-ink-muted">
      <p className="max-w-prose">
        <strong className="font-semibold text-ink">
          Educational project, not a medical device.
        </strong>{" "}
        SomnusAI must not be used to diagnose, screen for or treat any sleep disorder. The model was
        trained on 20 healthy adults from the Sleep-EDF database and has not been clinically
        validated.
      </p>
      <p className="mt-4">
        Data: Sleep-EDF Database Expanded (Kemp et al., 2000), PhysioNet, ODC-BY 1.0.
      </p>
    </footer>
  );
}
