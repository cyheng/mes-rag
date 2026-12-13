import DOMPurify from 'dompurify'
import { marked } from 'marked'
import type { CitationItem } from '../api'

const PURIFY_CONFIG = {
  USE_PROFILES: { html: true },
  ADD_ATTR: ['data-cite-idx', 'data-jump-page', 'data-doc-hint', 'target', 'rel'],
  FORBID_TAGS: ['style', 'form', 'input', 'textarea', 'select', 'iframe', 'object', 'embed'],
  FORBID_ATTR: ['style'],
}

/** 统一过滤 Markdown 渲染结果中的危险标签、事件属性与 javascript: 协议链接 */
export function sanitizeHtml(html: string): string {
  if (!html) return ''
  return DOMPurify.sanitize(html, PURIFY_CONFIG) as string
}

/** 安全渲染普通 Markdown 文档（预览、笔记等） */
export function renderMarkdownSafe(md: string): string {
  if (!md) return ''
  return sanitizeHtml(marked.parse(md, { breaks: true, gfm: true }) as string)
}

// Match [DocName P14], [DocName P14-16], [DocName P58 标题], [DocName Slide 7], [DocName §正文], [DocName §4.3 集成]
// Also tolerate accidental wrapping backticks like `[DocName P14]` so marked does not escape the button HTML.
const INLINE_CITE_RE =
  /`?\[([^\[\]\n]{2,160}?)\s+((?:(?:P\.?\s*|Slide\s*)(?:\d+(?:\s*-\s*(?:P\.?\s*|Slide\s*)?\d+)?|\?)(?:\s+[^\[\]\n]{1,36})?)|(?:§[^\[\]\n]{1,60}))\]`?/gi

function escapeHtml(s: string): string {
  return s
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;')
}

function shortDocLabel(docName: string, maxLen = 10): string {
  const cleaned = (docName || '')
    .trim()
    .replace(/\.(pdf|pptx?|docx?|md)$/i, '')
    .replace(/[（(]共\d+页[)）]/g, '')
    .trim()
  if (cleaned.length <= maxLen) return cleaned
  return `${cleaned.slice(0, maxLen)}…`
}

function normalizeLocator(locRaw: string): string {
  const trimmed = (locRaw || '').trim()
  if (trimmed.startsWith('§')) {
    return trimmed.replace(/\s+/g, ' ')
  }
  // Keep only the page/slide token if LLM appended a trailing description like "P58 胶囊充填工序流程图"
  const m = trimmed.match(/^((?:P\.?\s*|Slide\s*)(?:\d+(?:\s*-\s*(?:P\.?\s*|Slide\s*)?\d+)?|\?))/i)
  const core = m ? m[1] : trimmed
  return core
    .replace(/P\.\s*/gi, 'P')
    .replace(/P\s+(\d)/gi, 'P$1')
    .replace(/\s*-\s*/g, '-')
    .replace(/\s+/g, ' ')
    .trim()
}

function shortLocatorLabel(loc: string, maxLen = 10): string {
  if (!loc) return ''
  if (!loc.startsWith('§')) return loc
  if (loc.length <= maxLen) return loc
  return `${loc.slice(0, maxLen)}…`
}

export function parsePageRange(locator: string): { start: number; end: number } | null {
  if (!locator || locator.trim().startsWith('§')) return null
  const m = (locator || '').match(/(\d+)(?:\s*-\s*(?:P\.?\s*|Slide\s*)?(\d+))?/i)
  if (!m) return null
  const start = Number(m[1])
  const end = m[2] ? Number(m[2]) : start
  return { start, end }
}

function normName(s: string): string {
  return (s || '').toLowerCase().replace(/\s+/g, '')
}

function findMatchingCitationIndex(
  docHint: string,
  locatorText: string,
  citations: CitationItem[],
): number {
  if (!citations.length) return -1
  const normDoc = normName(docHint)
  const normLoc = locatorText.replace(/\s+/g, '').toLowerCase()
  const targetRange = parsePageRange(locatorText)

  // 1) Exact locator + doc name match
  let idx = citations.findIndex((c) => {
    const cLoc = (c.locator_label || '').replace(/\s+/g, '').toLowerCase()
    const cDoc = normName(c.doc_name)
    return cLoc === normLoc && (cDoc.includes(normDoc) || normDoc.includes(cDoc))
  })
  if (idx >= 0) return idx

  // 2) Section locator fuzzy match within same doc (e.g. §4.3 vs §4.3 与ERP集成)
  if (normLoc.startsWith('§')) {
    const secBody = normLoc.slice(1)
    idx = citations.findIndex((c) => {
      const cLoc = (c.locator_label || '').replace(/\s+/g, '').toLowerCase()
      const cDoc = normName(c.doc_name)
      const docMatch = cDoc.includes(normDoc) || normDoc.includes(cDoc)
      if (!docMatch) return false
      if (cLoc.includes(secBody) || (cLoc.startsWith('§') && secBody.includes(cLoc.slice(1)))) return true
      const cSec = normName(c.section_path || '')
      return Boolean(secBody) && (cSec.includes(secBody) || secBody.includes(cSec))
    })
    if (idx >= 0) return idx

    // Fallback to first citation of the matched document for §正文
    idx = citations.findIndex((c) => {
      const cDoc = normName(c.doc_name)
      return cDoc.includes(normDoc) || normDoc.includes(cDoc)
    })
    if (idx >= 0) return idx
  }

  // 3) Exact locator match
  idx = citations.findIndex((c) => (c.locator_label || '').replace(/\s+/g, '').toLowerCase() === normLoc)
  if (idx >= 0) return idx

  // 4) Doc name match + page falls inside citation page range
  if (targetRange) {
    idx = citations.findIndex((c) => {
      const cDoc = normName(c.doc_name)
      const r = parsePageRange(c.locator_label)
      return (
        r !== null &&
        targetRange.start >= r.start &&
        targetRange.start <= r.end &&
        (cDoc.includes(normDoc) || normDoc.includes(cDoc))
      )
    })
    if (idx >= 0) return idx

    // 5) Page falls inside any citation range
    idx = citations.findIndex((c) => {
      const r = parsePageRange(c.locator_label)
      return r !== null && targetRange.start >= r.start && targetRange.start <= r.end
    })
    if (idx >= 0) return idx
  }
  return -1
}

/**
 * Render Markdown answer / note with inline `[filename.pdf P32]` / `[doc.docx §正文]` / `[1]` markers
 * converted into sleek, clickable citation buttons that trigger exact-page + text-highlight navigation.
 */
export function renderAnswerWithCitations(
  md: string,
  citations: CitationItem[] = [],
  singleDocMode = false,
): string {
  if (!md) return ''

  // Replace [DocName P32] / [DocName Slide 44-50] / [DocName §正文] BEFORE marked runs
  let processed = md.replace(INLINE_CITE_RE, (_full, docHint: string, locRaw: string) => {
    const loc = normalizeLocator(locRaw)
    const cleanHint = docHint.trim()
    const idx = findMatchingCitationIndex(cleanHint, loc, citations)
    if (idx >= 0) {
      const cit = citations[idx]
      const dispLoc = shortLocatorLabel(loc || cit.locator_label)
      const label = singleDocMode ? dispLoc : `${shortDocLabel(cit.doc_name)} ${dispLoc}`
      const title = `${cit.doc_name} (${locRaw.trim() || cit.locator_label})`
      return `<button type="button" class="inline-cite-btn" data-cite-idx="${idx}" title="${escapeHtml(title)}">${escapeHtml(label)}</button>`
    }
    const pr = parsePageRange(loc)
    const dispLoc = shortLocatorLabel(loc)
    const label = singleDocMode ? dispLoc : `${shortDocLabel(cleanHint)} ${dispLoc}`
    const pageNum = pr ? pr.start : 1
    return `<button type="button" class="inline-cite-btn" data-jump-page="${pageNum}" data-doc-hint="${escapeHtml(cleanHint)}" title="${escapeHtml(cleanHint + ' (' + locRaw.trim() + ')')}">${escapeHtml(label)}</button>`
  })

  // Also convert standalone numeric references like [1], [2] (not followed by '(')
  if (citations.length) {
    processed = processed.replace(/\[(\d{1,2})\](?!\()/g, (_full, numStr: string) => {
      const refNo = Number(numStr)
      const idx = citations.findIndex((c) => c.ref_no === refNo)
      if (idx >= 0) {
        const cit = citations[idx]
        const label = shortLocatorLabel(cit.locator_label) || `[${refNo}]`
        const title = `${cit.doc_name} (${cit.locator_label})`
        return `<button type="button" class="inline-cite-btn" data-cite-idx="${idx}" title="${escapeHtml(title)}">${escapeHtml(label)}</button>`
      }
      return _full
    })
  }

  return sanitizeHtml(marked.parse(processed, { breaks: true, gfm: true }) as string)
}

/**
 * Filter & order bottom citation pills so only sources actually cited in the answer appear
 * (in order of first appearance), avoiding unreferenced noise pills.
 */
export function getReferencedCitations(md: string, citations: CitationItem[] = []): CitationItem[] {
  if (!citations.length) return []
  const ordered: CitationItem[] = []
  const seenChunkIds = new Set<number>()

  const pushIdx = (idx: number) => {
    if (idx < 0 || idx >= citations.length) return
    const c = citations[idx]
    if (!seenChunkIds.has(c.chunk_id)) {
      seenChunkIds.add(c.chunk_id)
      ordered.push(c)
    }
  }

  const reFull = new RegExp(INLINE_CITE_RE.source, 'gi')
  let m: RegExpExecArray | null
  while ((m = reFull.exec(md || '')) !== null) {
    pushIdx(findMatchingCitationIndex(m[1], normalizeLocator(m[2]), citations))
  }

  const reNum = /\[(\d{1,2})\](?!\()/g
  while ((m = reNum.exec(md || '')) !== null) {
    const refNo = Number(m[1])
    pushIdx(citations.findIndex((c) => c.ref_no === refNo))
  }

  if (ordered.length > 0) return ordered
  return citations.slice(0, 4)
}

export interface TextCitationRef {
  docHint: string
  locator: string
  page: number
}

/**
 * Fallback extractor for legacy notes saved before structured citations were persisted.
 */
export function extractTextCitations(md: string): TextCitationRef[] {
  const results: TextCitationRef[] = []
  const seen = new Set<string>()
  const reFull = new RegExp(INLINE_CITE_RE.source, 'gi')
  let m: RegExpExecArray | null
  while ((m = reFull.exec(md || '')) !== null) {
    const docHint = m[1].trim()
    const locator = normalizeLocator(m[2])
    const pr = parsePageRange(locator)
    const key = `${normName(docHint)}::${locator.toLowerCase()}`
    if (!seen.has(key)) {
      seen.add(key)
      results.push({ docHint, locator: shortLocatorLabel(locator, 14), page: pr ? pr.start : 1 })
    }
  }
  return results
}

/**
 * Parse a single citation string (such as quiz source_ref `[doc.pdf P14]` or `[doc.docx §4.3]`).
 */
export function parseSingleCitationText(raw: string): TextCitationRef | null {
  const refs = extractTextCitations(raw || '')
  return refs[0] || null
}

export function extractInlineCitationTarget(
  ev: MouseEvent,
  citations: CitationItem[],
): { citation?: CitationItem; jumpPage?: number; docHint?: string } | null {
  const el = (ev.target as HTMLElement | null)?.closest?.('.inline-cite-btn') as HTMLElement | null
  if (!el) return null
  const idxAttr = el.getAttribute('data-cite-idx')
  if (idxAttr !== null) {
    const idx = Number(idxAttr)
    if (!Number.isNaN(idx) && citations[idx]) {
      return { citation: citations[idx] }
    }
  }
  const pageAttr = el.getAttribute('data-jump-page')
  const docHint = el.getAttribute('data-doc-hint') || undefined
  if (pageAttr !== null) {
    const p = Number(pageAttr)
    if (!Number.isNaN(p) && p > 0) {
      return { jumpPage: p, docHint }
    }
  }
  return null
}
