import { createContext, memo, useContext, useMemo, type ComponentProps, type MouseEvent, type ReactNode } from "react";
import Markdown, { type ExtraProps } from "react-markdown";
import { MarkdownCode } from "./CodeFrame";
import { PreviewableImage } from "./ImageLightbox";
import { ChatFileLink, type ChatFileContext } from "./ChatFileLink";
import { workspaceContentUrl } from "../api";
import { classifyPreviewTarget, isDirectoryLinkPath, splitExternalTarget, splitFilePathPosition } from "../lib/filePath";
import { hasMathDelimiters, useMathPlugins } from "../lib/markdownMath";
import type { InlineFileMentionResolver } from "../lib/messageFiles";
import {
  GFM_PLUGINS, localMarkdownPath, markdownUrlTransform, resolveMarkdownImageSrc,
} from "../lib/markdownPlugins";

/**
 * Frozen plugin / component maps so a per-frame stream bump does not remount
 * every code block (new `components={{}}` identity was the flash). Streaming
 * skips KaTeX + highlight; settle flips `streaming` once and highlights. KaTeX
 * and remark-math are lazy-loaded only when the text contains math delimiters.
 */
const BASE_REMARK = GFM_PLUGINS;

function StreamCode({ className, children }: { className?: string; children?: ReactNode }) {
  const text = String(children ?? "").replace(/\n$/, "");
  if (className || text.includes("\n")) return <pre className="stream-pre">{text}</pre>;
  return <code>{children}</code>;
}

function MdTable({ children }: { children?: ReactNode }) {
  return <div className="md-table"><table>{children}</table></div>;
}

const STREAMING_COMPONENTS = {
  pre: ({ children }: { children?: ReactNode }) => <>{children}</>,
  code: StreamCode,
  table: MdTable,
};

type MarkdownAnchorProps = Pick<ComponentProps<"a">, "href" | "title" | "children">;

type MarkdownLinkProps = MarkdownAnchorProps & {
  localPath?: string;
  onOpenFile?: (path: string) => void;
  fileContext?: ChatFileContext;
};

export function MarkdownLink({ href, title, children, localPath, onOpenFile, fileContext }: MarkdownLinkProps) {
  if (localPath === undefined) return href ? <a href={href} title={title}>{children}</a> : <>{children}</>;
  if (fileContext) return <ChatFileLink path={localPath} context={fileContext} title={title} onOpenFile={onOpenFile}>{children}</ChatFileLink>;
  const cleanPath = splitFilePathPosition(localPath).path;
  const isDir = isDirectoryLinkPath(cleanPath);
  const { targetRoot, targetRel } = splitExternalTarget(cleanPath, "");
  const preview = onOpenFile && (isDir || classifyPreviewTarget(cleanPath) !== "unsupported")
    ? (e: MouseEvent<HTMLAnchorElement>) => {
      if (e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
      e.preventDefault();
      onOpenFile(localPath);
    }
    : undefined;
  if (isDir) {
    return <a href={workspaceContentUrl(targetRoot, targetRel)} title={title} onClick={preview}>{children}</a>;
  }
  return (
    <a href={workspaceContentUrl(targetRoot, targetRel, true)} title={title} download onClick={preview}>
      {children}
    </a>
  );
}

const SETTLED_COMPONENTS = {
  pre: ({ children }: { children?: ReactNode }) => <>{children}</>,
  code: MarkdownCode,
  table: MdTable,
};

const InsideLinkContext = createContext(false);

function InlineOrBlockCode({
  className,
  children,
  fileMentions,
  fileContext,
  onOpenFile,
}: {
  className?: string;
  children?: ReactNode;
  fileMentions?: InlineFileMentionResolver;
  fileContext?: ChatFileContext;
  onOpenFile?: (path: string) => void;
}) {
  const inLink = useContext(InsideLinkContext);
  const raw = String(children ?? "");
  if (/language-(\w+)/.test(className || "") || raw.includes("\n")) {
    return <MarkdownCode className={className}>{children}</MarkdownCode>;
  }
  if (!inLink && fileMentions && fileContext) {
    const hit = fileMentions.resolve(raw);
    if (hit) {
      return (
        <code className={className}>
          <ChatFileLink path={hit.path} title={hit.title} line={hit.line} endLine={hit.endLine} context={fileContext} onOpenFile={onOpenFile}>
            {children}
          </ChatFileLink>
        </code>
      );
    }
  }
  return <code className={className}>{children}</code>;
}

export const ChatMarkdown = memo(function ChatMarkdown({
  text,
  streaming = false,
  onOpenFile,
  fileContext,
  fileMentions,
}: {
  text: string;
  streaming?: boolean;
  onOpenFile?: (path: string) => void;
  fileContext?: ChatFileContext;
  fileMentions?: InlineFileMentionResolver;
}) {
  const mathPlugins = useMathPlugins(!streaming && hasMathDelimiters(text));
  const remarkPlugins = useMemo(
    () => (mathPlugins ? [...BASE_REMARK, mathPlugins.remarkMathCompat, mathPlugins.remarkMath] : BASE_REMARK),
    [mathPlugins],
  );
  const rehypePlugins = useMemo(
    () => (mathPlugins ? [mathPlugins.rehypeKatex] : undefined),
    [mathPlugins],
  );
  const components = useMemo(() => {
    const a = ({ node, ...props }: MarkdownAnchorProps & ExtraProps) => (
      <InsideLinkContext.Provider value={true}>
        <MarkdownLink {...props} localPath={localMarkdownPath(node)} onOpenFile={onOpenFile} fileContext={fileContext} />
      </InsideLinkContext.Provider>
    );
    const img = ({ node, src, alt }: { src?: string; alt?: string } & ExtraProps) => {
      const resolved = resolveMarkdownImageSrc(src, localMarkdownPath(node), fileContext);
      if (!resolved) return <img alt={alt || ""} />;
      return streaming ? <img src={resolved} alt={alt || ""} /> : <PreviewableImage src={resolved} alt={alt || ""} />;
    };
    if (streaming) return { ...STREAMING_COMPONENTS, a, img };
    const code = fileMentions && fileContext
      ? ({ className, children }: { className?: string; children?: ReactNode }) => (
        <InlineOrBlockCode className={className} fileMentions={fileMentions} fileContext={fileContext} onOpenFile={onOpenFile}>
          {children}
        </InlineOrBlockCode>
      )
      : SETTLED_COMPONENTS.code;
    return { ...SETTLED_COMPONENTS, a, img, code };
  }, [streaming, onOpenFile, fileContext, fileMentions]);
  return (
    <Markdown
      remarkPlugins={remarkPlugins}
      rehypePlugins={rehypePlugins}
      components={components}
      urlTransform={markdownUrlTransform}
    >
      {text}
    </Markdown>
  );
});
