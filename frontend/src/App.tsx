import React, { useEffect, useState } from 'react'
import { AnimatePresence } from 'framer-motion'
import { HeroLanding } from './components/HeroLanding'
import { ScannerWorkspace } from './components/ScannerWorkspace'
import { warmDashboardData } from './utils/prefetch'

export function App() {
  const [viewMode, setViewMode] = useState<'hero' | 'scanner' | 'profile'>('hero')

  useEffect(() => {
    warmDashboardData()
  }, [])

  return (
    <div style={{ position: 'relative', width: '100%', minHeight: '100vh', background: '#000000', overflowX: 'clip' }}>
      {/* Both surfaces overlap briefly on handoff so this feels like one product, not a page cut. */}
      <AnimatePresence initial={false} mode="sync">
        {viewMode === 'hero' ? (
          <HeroLanding
            key="hero"
            onLaunchScanner={() => setViewMode('scanner')}
            onOpenScanner={() => setViewMode('scanner')}
            onOpenAllergenProfile={() => setViewMode('profile')}
          />
        ) : (
          <ScannerWorkspace
            key="workspace"
            initialView={viewMode}
            onBackToHero={() => {
              window.scrollTo(0, 0)
              setViewMode('hero')
            }}
          />
        )}
      </AnimatePresence>
    </div>
  )
}

export default App
