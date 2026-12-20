import {
  Children,
  isValidElement,
  memo,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { openUrl } from "@tauri-apps/plugin-opener";
import ReactMarkdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import remend from "remend";
import { Check, MessageCirclePlus } from "lucide-react";
import { remarkCjkStrongBoundaries } from "../markdown";
import { isTauri, type LearningFeedback } from "../types";

// Module-hoisted plugin array & component map so react-markdown NEVER rebuilds
// its unified pipeline or re-parses historical blocks on unrelated renders.
const REMARK_PLUGINS = [remarkGfm, remarkCjkStrongBoundaries];

// Matches nanobot's `REMEND_OPTIONS = { htmlTags: false }`:
// repairs unclosed **bold**, *italic*, `code`, ~~del~~, and [links](url mid-stream
// so tokens never flash raw markdown markers or reflow/jump when closing delimiters arrive.
const REMEND_OPTIONS = { htmlTags: false } as const;

const MARKDOWN_COMPONENTS: Components = {
  a({ href, children, ...props }) {
    if (!href || href === "streamdown:incomplete-link") {
      return <>{children}</>;
    }
    return (
      <a
        {...props}
        href={href}
        rel="noopener noreferrer"
        onClick={(event) => {
          event.preventDefault();
          if (isTauri) {
            openUrl(href).catch(() => undefined);
          } else {
            window.open(href, "_blank", "noopener,noreferrer");
          }
        }}
      >
        {children}
      </a>
    );
  },
};

const MemoMarkdownBlock = memo(function MemoMarkdownBlock({
  content,
  components,
}: {
  content: string;
  components: Components;
}) {
  return (
    <div className="md-block">
      <ReactMarkdown remarkPlugins={REMARK_PLUGINS} components={components}>
        {content}
      </ReactMarkdown>
    </div>
  );
});

function headingText(children: ReactNode): string {
  const collect = (node: ReactNode): string => {
    if (typeof node === "string" || typeof node === "number") return String(node);
    if (Array.isArray(node)) return node.map(collect).join("");
    if (isValidElement(node)) {
      return collect((node.props as { children?: ReactNode }).children);
    }
    return "";
  };

  return Children.toArray(children)
    .map(collect)
    .join("")
    .replace(/\s+/g, " ")
    .trim();
}

const FEEDBACK_OPTIONS: ReadonlyArray<{
  value: LearningFeedback;
  label: string;
  description: string;
}> = [
  { value: "learned", label: "New to me", description: "Add as newly learned" },
  { value: "known", label: "Already knew", description: "Record as familiar" },
  { value: "practice", label: "Need practice", description: "Flag for future review" },
];

const FEEDBACK_LABELS: Record<LearningFeedback, string> = {
  learned: "Learned",
  known: "Known",
  practice: "Review",
};

const BreakdownHeading = memo(function BreakdownHeading({
  children,
  expression,
  feedback,
  pending,
  onFeedback,
  ...props
}: {
  children: ReactNode;
  expression: string;
  feedback?: LearningFeedback;
  pending?: boolean;
  onFeedback: (expression: string, feedback: LearningFeedback) => void;
} & Record<string, unknown>) {
  const [open, setOpen] = useState(false);
  const [placement, setPlacement] = useState<"down" | "up">("down");
  const wrapRef = useRef<HTMLSpanElement | null>(null);
  const triggerRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    if (!open) return;
    const close = (event: globalThis.PointerEvent) => {
      if (!wrapRef.current?.contains(event.target as Node)) setOpen(false);
    };
    const closeWithEscape = (event: globalThis.KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        event.stopPropagation();
        setOpen(false);
        triggerRef.current?.focus();
      }
    };
    document.addEventListener("pointerdown", close);
    window.addEventListener("keydown", closeWithEscape);
    return () => {
      document.removeEventListener("pointerdown", close);
      window.removeEventListener("keydown", closeWithEscape);
    };
  }, [open]);

  return (
    <h3 {...props} className="breakdown-heading">
      <span className="breakdown-heading-label">{children}</span>
      <span ref={wrapRef} className="breakdown-feedback-wrap">
        <button
          type="button"
          ref={triggerRef}
          className={`breakdown-feedback${feedback ? " is-selected" : ""}${pending ? " is-pending" : ""}`}
          aria-label={
            pending
              ? `Saving feedback for ${expression}`
              : feedback
                ? `Feedback: ${FEEDBACK_LABELS[feedback]}`
                : `Give feedback for ${expression}`
          }
          title={pending ? "Saving feedback" : "Learning feedback"}
          aria-expanded={open}
          aria-haspopup="menu"
          aria-busy={pending}
          disabled={!expression || pending}
          onClick={(event) => {
            event.preventDefault();
            event.stopPropagation();
            if (!open) {
              const containerBottom =
                (event.currentTarget.closest(".result-scroll") as HTMLElement | null)?.getBoundingClientRect().bottom ??
                window.innerHeight;
              setPlacement(
                event.currentTarget.getBoundingClientRect().bottom + 180 > containerBottom ? "up" : "down",
              );
            }
            setOpen((current) => !current);
          }}
        >
          {feedback ? <Check size={12.5} aria-hidden="true" /> : <MessageCirclePlus size={12.5} aria-hidden="true" />}
          <span>{pending ? "Saving…" : feedback ? FEEDBACK_LABELS[feedback] : "Feedback"}</span>
        </button>
        {open && !pending && (
          <div
            className={`breakdown-feedback-menu${placement === "up" ? " is-upward" : ""}`}
            role="menu"
            aria-label="Learning feedback"
          >
            {FEEDBACK_OPTIONS.map((option) => (
              <button
                key={option.value}
                type="button"
                className={`breakdown-feedback-option${feedback === option.value ? " is-current" : ""}`}
                role="menuitemradio"
                aria-checked={feedback === option.value}
                onClick={() => {
                  setOpen(false);
                  if (feedback !== option.value) onFeedback(expression, option.value);
                }}
              >
                <span className="breakdown-feedback-option-label">{option.label}</span>
                <small>{option.description}</small>
              </button>
            ))}
          </div>
        )}
      </span>
    </h3>
  );
});

/**
 * Splits Markdown into top-level blocks (keeping fenced code blocks and tables
 * intact) in one unified list. Both streaming AND completed renders use the EXACT
 * same block structure (`preserveStreamingLayout` from nanobot's MessageBubble.tsx),
 * so finishing a stream NEVER swaps DOM structure or triggers a layout jump!
 */
function splitMarkdownBlocks(markdown: string): string[] {
  const normalized = markdown.replace(/\r\n/g, "\n");
  if (!normalized.trim()) return [];
  const lines = normalized.split("\n");
  const blocks: string[] = [];
  let current: string[] = [];
  let inFence = false;

  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i];
    if (/^\s*(```|~~~)/.test(line)) {
      inFence = !inFence;
    }
    if (!inFence && line.trim() === "" && current.length > 0) {
      blocks.push(current.join("\n"));
      current = [];
    } else {
      current.push(line);
    }
  }
  if (current.length > 0) {
    const tail = current.join("\n");
    if (tail.trim()) {
      blocks.push(tail);
    }
  }
  return blocks;
}

export const MarkdownAnswer = memo(function MarkdownAnswer({
  content,
  streaming = false,
  interactiveHeadings = false,
  feedbackHeadings,
  pendingHeadings,
  onFeedback,
}: {
  content: string;
  streaming?: boolean;
  interactiveHeadings?: boolean;
  feedbackHeadings?: ReadonlyMap<string, LearningFeedback>;
  pendingHeadings?: ReadonlySet<string>;
  onFeedback?: (expression: string, feedback: LearningFeedback) => void;
}) {
  const blocks = useMemo(() => {
    const prepared = streaming ? remend(content, REMEND_OPTIONS) : content;
    return splitMarkdownBlocks(prepared);
  }, [content, streaming]);

  const components = useMemo<Components>(() => {
    if (!interactiveHeadings || !onFeedback) return MARKDOWN_COMPONENTS;
    return {
      ...MARKDOWN_COMPONENTS,
      h3({ children, node: _node, ...props }) {
        const expression = headingText(children);
        const feedback = feedbackHeadings?.get(expression);
        const pending = pendingHeadings?.has(expression) ?? false;
        return (
          <BreakdownHeading
            {...props}
            expression={expression}
            feedback={feedback}
            pending={pending}
            onFeedback={onFeedback}
          >
            {children}
          </BreakdownHeading>
        );
      },
    };
  }, [feedbackHeadings, interactiveHeadings, onFeedback, pendingHeadings]);

  return (
    <article className={`markdown-answer${streaming ? " is-streaming" : ""}`}>
      {blocks.map((block, index) => (
        <MemoMarkdownBlock key={index} content={block} components={components} />
      ))}
    </article>
  );
});
