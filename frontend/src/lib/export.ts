/** PNG / PDF export of a DOM node (libraries are loaded only when used). */

const skip = (node: HTMLElement) => !(node.dataset && "noExport" in node.dataset);

/** A theme colour variable ("10 16 48") as numbers. */
function themeRgb(name: string): [number, number, number] {
  const v = getComputedStyle(document.documentElement).getPropertyValue(`--${name}`).trim();
  const [r, g, b] = v.split(/\s+/).map(Number);
  return [r, g, b];
}

function background(): string {
  return `rgb(${themeRgb("bg").join(" ")})`;
}

export function safeFileName(name: string): string {
  return (
    name
      .replace(/\.edf$/i, "")
      .replace(/[^a-z0-9-_]+/gi, "-")
      .replace(/^-+|-+$/g, "")
      .slice(0, 60) || "night"
  );
}

async function render(node: HTMLElement): Promise<string> {
  const { toPng } = await import("html-to-image");
  return toPng(node, {
    pixelRatio: 2,
    backgroundColor: background(),
    filter: skip,
    cacheBust: true,
  });
}

function download(href: string, filename: string) {
  const a = document.createElement("a");
  a.href = href;
  a.download = filename;
  a.click();
}

export async function exportPng(node: HTMLElement, name: string) {
  download(await render(node), `somnus-${safeFileName(name)}.png`);
}

export async function exportPdf(node: HTMLElement, name: string, disclaimer: string) {
  const [png, { jsPDF }] = await Promise.all([render(node), import("jspdf")]);
  const img = new Image();
  img.src = png;
  await img.decode();
  const pdf = new jsPDF({ unit: "pt", format: "a4", orientation: "portrait", compress: true });
  const pageW = pdf.internal.pageSize.getWidth();
  const pageH = pdf.internal.pageSize.getHeight();
  const margin = 28;
  const footer = 24;
  const w = pageW - margin * 2;
  const scale = w / img.width;
  const sliceH = Math.floor((pageH - margin * 2 - footer) / scale); // source px per page

  // Slice the tall image into pages.
  const canvas = document.createElement("canvas");
  canvas.width = img.width;
  const ctx = canvas.getContext("2d")!;
  for (let y = 0, page = 0; y < img.height; y += sliceH, page++) {
    const h = Math.min(sliceH, img.height - y);
    canvas.height = h;
    ctx.drawImage(img, 0, y, img.width, h, 0, 0, img.width, h);
    if (page > 0) pdf.addPage();
    pdf.setFillColor(...themeRgb("bg"));
    pdf.rect(0, 0, pageW, pageH, "F");
    pdf.addImage(canvas.toDataURL("image/jpeg", 0.9), "JPEG", margin, margin, w, h * scale);
    pdf.setFontSize(8);
    pdf.setTextColor(...themeRgb("ink-muted"));
    pdf.text(`SomnusAI. ${disclaimer}`, margin, pageH - margin / 2 - 4);
  }
  pdf.save(`somnus-${safeFileName(name)}.pdf`);
}
