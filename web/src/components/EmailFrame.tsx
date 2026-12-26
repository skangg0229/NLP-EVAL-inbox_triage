import { Image, ImageOff } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../lib/api";

/** The email as its sender laid it out, in a sandboxed iframe sized to its content.
 *
 * Remote images are blocked until the user loads them: loading them tells the sender the email
 * was opened, and contacts servers other than Gmail. */
export function EmailFrame({ emailId }: { emailId: string }) {
  const [images, setImages] = useState(false);
  const [blocked, setBlocked] = useState(0);
  const [height, setHeight] = useState(320);
  const ref = useRef<HTMLIFrameElement>(null);
  const observer = useRef<ResizeObserver | null>(null);

  useEffect(() => {
    setImages(false);
    setBlocked(0);
    setHeight(320);
  }, [emailId]);
  useEffect(() => () => observer.current?.disconnect(), []);

  const fit = useCallback(() => {
    const frame = ref.current;
    const doc = frame?.contentDocument;
    if (!frame || !doc?.body) return;
    // Fit wide layouts (e.g. 650px newsletters) to the pane, like Gmail's "fit to width".
    doc.body.style.zoom = "1";
    const available = frame.clientWidth;
    const needed = doc.documentElement.scrollWidth;
    const zoom = needed > available + 2 ? available / needed : 1;
    doc.body.style.zoom = String(zoom);
    // The frame grows to its content, so it never scrolls itself (the wheel scrolls the pane).
    doc.documentElement.style.overflow = "hidden";
    const border = frame.offsetHeight - frame.clientHeight;
    setHeight(Math.max(120, Math.ceil(doc.documentElement.scrollHeight) + border));
  }, []);

  const onLoad = useCallback(() => {
    const doc = ref.current?.contentDocument;
    if (!doc?.body) return;
    fit();
    setBlocked(doc.querySelectorAll("img[data-blocked-src]").length);
    observer.current?.disconnect();
    observer.current = new ResizeObserver(() => fit());
    observer.current.observe(ref.current!); // the pane was resized
    // Images finishing loading change the height.
    doc.querySelectorAll("img").forEach((img) => img.addEventListener("load", fit, { once: true }));
  }, [fit]);

  return (
    <div>
      {blocked > 0 && !images && (
        <div className="mb-3 flex items-center gap-3 rounded-lg border border-zinc-200 bg-zinc-50 px-3 py-2 text-xs text-zinc-600">
          <ImageOff className="h-4 w-4 shrink-0 text-zinc-400" />
          <span className="flex-1">
            {blocked} remote {blocked === 1 ? "image is" : "images are"} hidden to protect your privacy.
          </span>
          <button
            type="button"
            onClick={() => setImages(true)}
            className="inline-flex items-center gap-1.5 rounded-md bg-white px-2 py-1 font-medium text-zinc-700 shadow-sm ring-1 ring-zinc-200 hover:bg-zinc-50"
          >
            <Image className="h-3.5 w-3.5" /> Load images
          </button>
        </div>
      )}
      <iframe
        ref={ref}
        key={`${emailId}-${images}`}
        title="Email content"
        src={api.documentUrl(emailId, images)}
        sandbox="allow-same-origin allow-popups allow-popups-to-escape-sandbox"
        referrerPolicy="no-referrer"
        onLoad={onLoad}
        style={{ height }}
        className="w-full rounded-lg border border-zinc-200 bg-white"
      />
    </div>
  );
}
