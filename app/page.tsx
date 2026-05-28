import fs from 'fs'
import path from 'path'
import React from 'react'
import katex from 'katex'
import 'katex/dist/katex.min.css'

function formatTextSegment(text: string) {
  return text
    .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
    .replace(/\*([^*]+)\*/g, '<em>$1</em>')
}

function renderInline(text: string) {
  const parts: string[] = []
  let buffer = ''
  let i = 0

  const flushBuffer = () => {
    if (buffer) {
      parts.push(formatTextSegment(buffer))
      buffer = ''
    }
  }

  while (i < text.length) {
    const char = text[i]
    const nextChar = i + 1 < text.length ? text[i + 1] : ''

    if (char === '\\') {
      buffer += char
      if (nextChar) {
        buffer += nextChar
        i += 2
        continue
      }
    }

    if (char === '$' && nextChar !== '$') {
      let j = i + 1
      let found = false

      while (j < text.length) {
        if (text[j] === '$' && text[j - 1] !== '\\') {
          found = true
          break
        }
        j += 1
      }

      if (found) {
        const math = text.slice(i + 1, j)
        flushBuffer()
        parts.push(
          katex.renderToString(math, {
            displayMode: false,
            throwOnError: false,
          }),
        )
        i = j + 1
        continue
      }
    }

    buffer += char
    i += 1
  }

  flushBuffer()
  return parts.join('')
}

function MarkdownDocument({ content }: { content: string }) {
  const lines = content.replace(/\r\n/g, '\n').split('\n')
  const nodes: React.ReactNode[] = []
  let i = 0

  while (i < lines.length) {
    const line = lines[i].trimEnd()

    if (!line.trim()) {
      i += 1
      continue
    }

    if (line.startsWith('# ')) {
      nodes.push(
        <h1 key={`h1-${i}`} className="mt-8 text-3xl font-bold tracking-tight text-slate-950 first:mt-0">
          {line.slice(2)}
        </h1>,
      )
      i += 1
      continue
    }

    if (line.startsWith('## ')) {
      nodes.push(
        <h2 key={`h2-${i}`} className="mt-8 text-2xl font-bold text-slate-950">
          {line.slice(3)}
        </h2>,
      )
      i += 1
      continue
    }

    if (line.startsWith('### ')) {
      nodes.push(
        <h3 key={`h3-${i}`} className="mt-6 text-xl font-semibold text-slate-950">
          {line.slice(4)}
        </h3>,
      )
      i += 1
      continue
    }

    if (line.startsWith('#### ')) {
      nodes.push(
        <h4 key={`h4-${i}`} className="mt-5 text-lg font-semibold text-slate-950">
          {line.slice(5)}
        </h4>,
      )
      i += 1
      continue
    }

    if (line.startsWith('```')) {
      const language = line.slice(3).trim()
      const codeLines: string[] = []
      i += 1
      while (i < lines.length && !lines[i].trim().startsWith('```')) {
        codeLines.push(lines[i])
        i += 1
      }
      i += 1
      nodes.push(
        <pre key={`code-${i}`} className="my-4 overflow-x-auto rounded-xl bg-slate-900 p-4 text-sm text-slate-100">
          {language ? (
            <div className="mb-2 text-xs font-semibold uppercase tracking-[0.2em] text-slate-400">
              {language}
            </div>
          ) : null}
          <code className="whitespace-pre">{codeLines.join('\n')}</code>
        </pre>,
      )
      continue
    }

    if (/^\s*[-*]\s+/.test(line)) {
      const items: string[] = []
      while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\s*[-*]\s+/, '').trim())
        i += 1
      }
      nodes.push(
        <ul key={`ul-${i}`} className="ml-6 list-disc space-y-2">
          {items.map((item) => (
            <li key={item} dangerouslySetInnerHTML={{ __html: renderInline(item) }} />
          ))}
        </ul>,
      )
      continue
    }

    if (/^\d+\.\s+/.test(line)) {
      const items: string[] = []
      while (i < lines.length && /^\d+\.\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\d+\.\s+/, '').trim())
        i += 1
      }
      nodes.push(
        <ol key={`ol-${i}`} className="ml-6 list-decimal space-y-2">
          {items.map((item) => (
            <li key={item} dangerouslySetInnerHTML={{ __html: renderInline(item) }} />
          ))}
        </ol>,
      )
      continue
    }

    if (line.startsWith('$$')) {
      const math: string[] = []
      i += 1
      while (i < lines.length && !lines[i].trim().startsWith('$$')) {
        math.push(lines[i])
        i += 1
      }
      i += 1
      const mathBlock = math.join('\n')
      nodes.push(
        <div
          key={`math-${i}`}
          className="my-4 overflow-x-auto"
          dangerouslySetInnerHTML={{
            __html: katex.renderToString(mathBlock, {
              displayMode: true,
              throwOnError: false,
            }),
          }}
        />,
      )
      continue
    }

    const paragraph: string[] = [line.trim()]
    i += 1
    while (
      i < lines.length &&
      lines[i].trim() &&
      !/^#{1,4}\s+/.test(lines[i]) &&
      !/^\s*[-*]\s+/.test(lines[i]) &&
      !/^\d+\.\s+/.test(lines[i]) &&
      !lines[i].trim().startsWith('$$') &&
      !lines[i].trim().startsWith('```')
    ) {
      paragraph.push(lines[i].trim())
      i += 1
    }

    nodes.push(
      <p key={`p-${i}`} className="leading-8 text-slate-800" dangerouslySetInnerHTML={{ __html: renderInline(paragraph.join(' ')) }} />,
    )
  }

  return <>{nodes}</>
}

export default function Home() {
  const reportPath = path.join(process.cwd(), 'docs', 'SP06_Project_Report.md')
  let report = 'Report file not found.'

  try {
    report = fs.readFileSync(reportPath, 'utf8')
  } catch {
    // Keep fallback text when the file cannot be read.
  }

  return (
    <main className="min-h-[calc(100vh-72px)] px-4 py-10 sm:px-6 lg:px-8">
      <article className="mx-auto w-full max-w-4xl">
        <MarkdownDocument content={report} />
      </article>
    </main>
  )
}