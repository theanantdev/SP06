import fs from 'fs'
import path from 'path'
import React from 'react'

function renderInline(text: string) {
  return text
    .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
    .replace(/\*([^*]+)\*/g, '<em>$1</em>')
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
      nodes.push(
        <pre key={`math-${i}`} className="my-4 whitespace-pre-wrap font-mono text-sm text-slate-700">
          {math.join('\n')}
        </pre>,
      )
      continue
    }

    const paragraph: string[] = [line.trim()]
    i += 1
    while (i < lines.length && lines[i].trim() && !/^#{1,4}\s+/.test(lines[i]) && !/^\s*[-*]\s+/.test(lines[i]) && !/^\d+\.\s+/.test(lines[i]) && !lines[i].trim().startsWith('$$')) {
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