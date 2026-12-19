import DOMPurify from 'dompurify';
import hljs from 'highlight.js/lib/core';
import bash from 'highlight.js/lib/languages/bash';
import cpp from 'highlight.js/lib/languages/cpp';
import css from 'highlight.js/lib/languages/css';
import diff from 'highlight.js/lib/languages/diff';
import dockerfile from 'highlight.js/lib/languages/dockerfile';
import go from 'highlight.js/lib/languages/go';
import ini from 'highlight.js/lib/languages/ini';
import java from 'highlight.js/lib/languages/java';
import javascript from 'highlight.js/lib/languages/javascript';
import json from 'highlight.js/lib/languages/json';
import markdownLang from 'highlight.js/lib/languages/markdown';
import plaintext from 'highlight.js/lib/languages/plaintext';
import python from 'highlight.js/lib/languages/python';
import rust from 'highlight.js/lib/languages/rust';
import sql from 'highlight.js/lib/languages/sql';
import typescript from 'highlight.js/lib/languages/typescript';
import xml from 'highlight.js/lib/languages/xml';
import yaml from 'highlight.js/lib/languages/yaml';
import katex from 'katex';
import { Marked, type Tokens } from 'marked';
import type { CitationSource } from '../types/api';

const HLJS_LANGUAGES: Record<string, typeof python> = {
  bash,
  sh: bash,
  shell: bash,
  cpp,
  c: cpp,
  css,
  diff,
  dockerfile,
  go,
  ini,
  toml: ini,
  java,
  javascript,
  js: javascript,
  json,
  markdown: markdownLang,
  md: markdownLang,
  plaintext,
  text: plaintext,
  python,
  py: python,
  rust,
  rs: rust,
  sql,
  typescript,
  ts: typescript,
  xml,
  html: xml,
  yaml,
  yml: yaml,
};

for (const [name, lang] of Object.entries(HLJS_LANGUAGES)) {
  hljs.registerLanguage(name, lang);
}

let sanitizerHookInstalled = false;

export function escapeHtml(text: string): string {
  return (text || '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function ensureSanitizerHook(): void {
  if (sanitizerHookInstalled || typeof DOMPurify?.addHook !== 'function') return;
  DOMPurify.addHook('afterSanitizeAttributes', (node) => {
    if (node.tagName === 'A' && node.hasAttribute('href')) {
      const href = (node.getAttribute('href') || '').trim();
      if (!/^(https?:\/\/|mailto:|#|\/(?!\/))/i.test(href)) {
        node.removeAttribute('href');
      } else {
        node.setAttribute('target', '_blank');
        node.setAttribute('rel', 'noopener noreferrer nofollow');
      }
    }
  });
  sanitizerHookInstalled = true;
}

const markedInstance = new Marked({
  breaks: true,
  gfm: true,
  renderer: {
    code(this: unknown, token: Tokens.Code): string {
      const langRaw = (token.lang || '').trim().toLowerCase();
      const rawCode = token.text || '';

      if (langRaw === 'mermaid') {
        const escaped = escapeHtml(rawCode);
        return (
          '<div class="aurora-mermaid-card">' +
          '<div class="code-block-header">' +
          '<span class="code-lang-tag">MERMAID</span>' +
          '</div>' +
          `<div class="aurora-mermaid-stage"><pre class="aurora-mermaid-source"><code>${escaped}</code></pre></div>` +
          '</div>'
        );
      }

      const validLang = langRaw && hljs.getLanguage(langRaw) ? langRaw : '';
      const highlighted = validLang
        ? hljs.highlight(rawCode, { language: validLang }).value
        : hljs.highlightAuto(rawCode).value;
      const displayLang = (validLang || langRaw || 'text').toUpperCase();

      return (
        '<div class="code-block-wrap">' +
        '<div class="code-block-header">' +
        `<span class="code-lang-tag">${escapeHtml(displayLang)}</span>` +
        '</div>' +
        `<pre><code class="hljs language-${escapeHtml(validLang || 'plaintext')}">${highlighted}</code></pre>` +
        '</div>'
      );
    },
  },
});

interface MathToken {
  placeholder: string;
  expr: string;
  displayMode: boolean;
}

function extractMathOutsideCode(raw: string): { masked: string; tokens: MathToken[] } {
  const codeSpans: string[] = [];
  // 1. Temporarily shield fenced code blocks and inline code so `$` in code is untouched
  let work = raw.replace(/```[\s\S]*?```|`[^`\n]+`/g, (match) => {
    const idx = codeSpans.length;
    codeSpans.push(match);
    return `AURORACODESHIELD${idx}END`;
  });

  const tokens: MathToken[] = [];
  const pushMath = (expr: string, displayMode: boolean): string => {
    const idx = tokens.length;
    const placeholder = `AURORAMATHTOKEN${idx}END`;
    tokens.push({ placeholder, expr: expr.trim(), displayMode });
    return displayMode ? `\n\n${placeholder}\n\n` : placeholder;
  };

  // 2. Display math: $$...$$ and \[...\]
  work = work.replace(/\$\$([\s\S]+?)\$\$/g, (_m, expr: string) => pushMath(expr, true));
  work = work.replace(/\\\[([\s\S]+?)\\\]/g, (_m, expr: string) => pushMath(expr, true));

  // 3. Inline math: \(...\) and single $...$ (avoiding currency like "$100 and $200")
  work = work.replace(/\\\((.+?)\\\)/g, (_m, expr: string) => pushMath(expr, false));
  work = work.replace(/(^|[^\\$])\$([^\s$](?:[^$\n]*?[^\s$])?)\$(?!\d)/g, (m, pre: string, expr: string) => {
    // Skip pure currency numbers like $100
    if (/^\d+(?:[.,]\d+)?$/.test(expr.trim())) return m;
    return `${pre}${pushMath(expr, false)}`;
  });

  // 4. Restore shielded code blocks before marked parses them
  work = work.replace(/AURORACODESHIELD(\d+)END/g, (_m, idxStr: string) => codeSpans[Number(idxStr)] || '');
  return { masked: work, tokens };
}

export function renderSafeMarkdown(text: string): string {
  const raw = text || '';
  if (!raw.trim()) return '';

  // Fail-closed: if DOMPurify is ever unavailable, return escaped plain text.
  if (typeof DOMPurify?.sanitize !== 'function') {
    return `<p>${escapeHtml(raw).replace(/\n/g, '<br>')}</p>`;
  }

  ensureSanitizerHook();
  const { masked, tokens } = extractMathOutsideCode(raw);
  const rendered = markedInstance.parse(masked, { async: false }) as string;

  let safeHtml = DOMPurify.sanitize(rendered, {
    USE_PROFILES: { html: true },
    FORBID_TAGS: [
      'style',
      'script',
      'iframe',
      'object',
      'embed',
      'form',
      'input',
      'textarea',
      'select',
      'button',
      'meta',
      'link',
      'base',
    ],
    FORBID_ATTR: [
      'style',
      'onerror',
      'onload',
      'onclick',
      'onmouseover',
      'onfocus',
      'onblur',
      'srcdoc',
    ],
    ALLOW_DATA_ATTR: false,
    ALLOWED_URI_REGEXP: /^(?:(?:https?|mailto):|[^a-z]|[a-z+.-]+(?:[^a-z+.\-:]|$))/i,
  });

  // Restore math placeholders with KaTeX in strict XSS-safe mode (`trust: false`)
  if (tokens.length > 0) {
    for (const token of tokens) {
      let mathHtml: string;
      try {
        mathHtml = katex.renderToString(token.expr, {
          displayMode: token.displayMode,
          throwOnError: false,
          strict: 'ignore',
          trust: false,
          maxExpand: 200,
          maxSize: 10,
        });
      } catch {
        mathHtml = `<code>${escapeHtml(token.expr)}</code>`;
      }
      const wrapped = token.displayMode
        ? `<div class="aurora-katex-block">${mathHtml}</div>`
        : `<span class="aurora-katex-inline">${mathHtml}</span>`;
      safeHtml = safeHtml.replace(token.placeholder, wrapped);
    }
  }

  return safeHtml;
}

export function renderMarkdownWithCitations(
  text: string,
  citations?: CitationSource[] | null
): string {
  const safeHtml = renderSafeMarkdown(text);
  if (typeof document === 'undefined') {
    return safeHtml;
  }

  const container = document.createElement('div');
  container.innerHTML = safeHtml;

  // Attach safe copy buttons to code & mermaid headers post-sanitization (so <button> stays forbidden in LLM HTML)
  container.querySelectorAll('.code-block-header').forEach((header) => {
    const isMermaid = !!header.closest('.aurora-mermaid-card');
    const copyBtn = document.createElement('button');
    copyBtn.type = 'button';
    copyBtn.className = 'code-copy-btn';
    copyBtn.textContent = isMermaid ? '复制源码' : '复制代码';
    header.appendChild(copyBtn);
  });

  if (!Array.isArray(citations) || citations.length === 0) {
    return container.innerHTML;
  }

  const maxId = citations.length;

  const skipTags = new Set(['CODE', 'PRE', 'A', 'BUTTON', 'SCRIPT', 'STYLE', 'MATH', 'ANNOTATION']);
  const walker = document.createTreeWalker(container, NodeFilter.SHOW_TEXT);
  const textNodes: Text[] = [];
  let current: Node | null;

  while ((current = walker.nextNode())) {
    let parent = current.parentElement;
    let skip = false;
    while (parent && parent !== container) {
      if (skipTags.has(parent.tagName) || parent.classList.contains('katex')) {
        skip = true;
        break;
      }
      parent = parent.parentElement;
    }
    if (!skip && /\[\d{1,2}\]/.test(current.nodeValue || '')) {
      textNodes.push(current as Text);
    }
  }

  for (const node of textNodes) {
    const value = node.nodeValue || '';
    const regex = /\[(\d{1,2})\]/g;
    let lastIndex = 0;
    let match: RegExpExecArray | null;
    let changed = false;
    const frag = document.createDocumentFragment();

    while ((match = regex.exec(value)) !== null) {
      const num = parseInt(match[1], 10);
      if (num < 1 || num > maxId) continue;
      changed = true;
      if (match.index > lastIndex) {
        frag.appendChild(document.createTextNode(value.slice(lastIndex, match.index)));
      }
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'cite-badge';
      btn.setAttribute('data-cite-id', String(num));
      const citeObj = citations[num - 1];
      btn.title = `查看来源 [${num}]: ${citeObj?.title || citeObj?.filename || ''}`;
      btn.textContent = `[${num}]`;
      frag.appendChild(btn);
      lastIndex = match.index + match[0].length;
    }

    if (changed) {
      if (lastIndex < value.length) {
        frag.appendChild(document.createTextNode(value.slice(lastIndex)));
      }
      node.parentNode?.replaceChild(frag, node);
    }
  }

  return container.innerHTML;
}

let mermaidModulePromise: Promise<typeof import('mermaid')> | null = null;
let mermaidCounter = 1;

export async function hydrateMermaidDiagrams(
  rootEl: HTMLElement | null,
  themeMode: 'light' | 'dark'
): Promise<void> {
  if (!rootEl) return;
  const stages = rootEl.querySelectorAll<HTMLElement>('.aurora-mermaid-stage');
  if (!stages.length) return;

  if (!mermaidModulePromise) {
    mermaidModulePromise = import('mermaid');
  }
  const { default: mermaid } = await mermaidModulePromise;
  mermaid.initialize({
    startOnLoad: false,
    securityLevel: 'strict',
    suppressErrorRendering: true,
    htmlLabels: false,
    flowchart: { htmlLabels: false },
    theme: themeMode === 'dark' ? 'dark' : 'default',
    fontFamily: 'Inter, "Noto Sans SC", system-ui, sans-serif',
  });

  for (const stage of Array.from(stages)) {
    const srcEl = stage.querySelector<HTMLElement>('.aurora-mermaid-source code');
    if (!srcEl) continue;
    const diagramDef = (srcEl.textContent || '').trim();
    if (!diagramDef) continue;

    const renderId = `aurora-mmd-${mermaidCounter++}`;
    try {
      const valid = await mermaid.parse(diagramDef, { suppressErrors: true });
      if (!valid) {
        stage.classList.remove('mermaid-ready');
        continue;
      }
      const { svg } = await mermaid.render(renderId, diagramDef);
      const safeSvg = DOMPurify.sanitize(svg, {
        USE_PROFILES: { svg: true, svgFilters: true },
        FORBID_TAGS: ['script', 'foreignObject'],
      });
      const prevSvg = stage.querySelector('.aurora-mermaid-rendered');
      if (prevSvg) prevSvg.remove();
      const wrap = document.createElement('div');
      wrap.className = 'aurora-mermaid-rendered';
      wrap.innerHTML = safeSvg;
      stage.appendChild(wrap);
      stage.classList.add('mermaid-ready');
    } catch {
      // Clean up any stray error container Mermaid might mount and fall back to raw code preview
      document.getElementById(`d${renderId}`)?.remove();
      document.getElementById(renderId)?.remove();
      stage.classList.remove('mermaid-ready');
    }
  }
}
