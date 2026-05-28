import './globals.css'
import { Inter } from 'next/font/google'
import Link from 'next/link'

const inter = Inter({ subsets: ['latin'] })

export const metadata = {
  title: 'Resistor Vision',
  description: 'Resistor calculator, live scan, and AI scan tools',
}

export default function RootLayout({
  children,
}: {
  children: React.ReactNode
}) {
  return (
    <html lang="en">
      <body className={inter.className}>
        <div className="min-h-screen bg-slate-50 text-slate-950">
          <header className="sticky top-0 z-50 border-b border-slate-200/80 bg-white/90 backdrop-blur">
            <div className="mx-auto flex w-full max-w-7xl items-center justify-between gap-4 px-4 py-3 sm:px-6 lg:px-8">
              <Link href="/" className="flex items-center gap-3">
                <span className="flex h-10 w-10 items-center justify-center rounded-2xl bg-slate-900 text-sm font-black text-white shadow-md">
                  SP06
                </span>
                <div>
                  <p className="text-xs font-black uppercase tracking-[0.24em] text-slate-500">SP06</p>
                  <p className="text-sm font-semibold text-slate-700">Scan, calculate, and verify resistor values</p>
                </div>
              </Link>

              <nav className="flex flex-wrap items-center gap-2 text-sm font-semibold">
                <Link
                  href="/calculate"
                  className="rounded-full border border-slate-200 bg-slate-50 px-4 py-2 text-slate-700 transition hover:border-slate-300 hover:bg-white"
                >
                  Calculator
                </Link>
                <Link
                  href="/scan"
                  className="rounded-full border border-slate-200 bg-slate-50 px-4 py-2 text-slate-700 transition hover:border-slate-300 hover:bg-white"
                >
                  Live Scan
                </Link>
                <Link
                  href="/ai-scan"
                  className="rounded-full border border-slate-900 bg-slate-900 px-4 py-2 text-white transition hover:bg-slate-700"
                >
                  AI Scan
                </Link>
              </nav>
            </div>
          </header>

          <main className="bg-white">{children}</main>
        </div>
      </body>
    </html>
  )
}
