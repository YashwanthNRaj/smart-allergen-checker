import React, { useCallback, useEffect, useRef } from 'react'
import { motion, useIsPresent, useReducedMotion } from 'framer-motion'
import { GuardianCanvas } from './GuardianCanvas'

interface HeroLandingProps {
  onLaunchScanner: () => void
  onOpenScanner: () => void
  onOpenAllergenProfile: () => void
}

export const HeroLanding: React.FC<HeroLandingProps> = ({
  onLaunchScanner,
  onOpenScanner,
  onOpenAllergenProfile,
}) => {
  const isPresent = useIsPresent()
  const reduceMotion = useReducedMotion()
  const scrollTrackRef = useRef<HTMLDivElement>(null)
  const scrollProgressRef = useRef(0)
  const scrollFrameRef = useRef<number | null>(null)
  const autoScrollAnimRef = useRef<number | null>(null)
  const isAutoAdvancingRef = useRef(false)
  const triggeredRef = useRef(false)

  const headerRef = useRef<HTMLElement>(null)
  const leftLabelRef = useRef<HTMLHeadingElement>(null)
  const rightLabelRef = useRef<HTMLHeadingElement>(null)
  const ctaWrapRef = useRef<HTMLDivElement>(null)
  const portalRef = useRef<HTMLDivElement>(null)

  const applyScrollVisuals = useCallback((p: number) => {
    const clamp = (value: number) => Math.min(1, Math.max(0, value))
    const easeOut = (value: number) => 1 - Math.pow(1 - clamp(value), 3)
    const titleProgress = easeOut((p - 0.08) / 0.28)
    const ctaProgress = easeOut((p - 0.12) / 0.28)
    const headerProgress = easeOut((p - 0.38) / 0.24)
    // The final veil only appears once the camera is already deep inside the pouch.
    // It bridges the foil interior to the actual workspace without a hard cut.
    const veilProgress = easeOut((p - 0.93) / 0.065)
    const titleFade = 1 - titleProgress
    const ctaFade = 1 - ctaProgress
    const headerOpacity = 1 - headerProgress

    if (headerRef.current) {
      headerRef.current.style.opacity = headerOpacity.toFixed(3)
    }
    if (leftLabelRef.current) {
      leftLabelRef.current.style.opacity = titleFade.toFixed(3)
      leftLabelRef.current.style.transform = `translate3d(0, -${(titleProgress * 16).toFixed(1)}px, 0)`
    }
    if (rightLabelRef.current) {
      rightLabelRef.current.style.opacity = titleFade.toFixed(3)
      rightLabelRef.current.style.transform = `translate3d(0, -${(titleProgress * 16).toFixed(1)}px, 0)`
    }
    if (ctaWrapRef.current) {
      ctaWrapRef.current.style.opacity = ctaFade.toFixed(3)
      ctaWrapRef.current.style.transform = `translate3d(-50%, ${(ctaProgress * 18).toFixed(1)}px, 0)`
      ctaWrapRef.current.style.pointerEvents = ctaFade < 0.15 ? 'none' : 'auto'
    }
    if (portalRef.current) {
      portalRef.current.style.opacity = veilProgress.toFixed(3)
    }
  }, [])

  useEffect(() => {
    window.scrollTo(0, 0)
    triggeredRef.current = false
    isAutoAdvancingRef.current = false
    scrollProgressRef.current = 0
    applyScrollVisuals(0)

    const updateScrollProgress = () => {
      scrollFrameRef.current = null
      if (triggeredRef.current || isAutoAdvancingRef.current) return
      const el = scrollTrackRef.current
      if (!el) return
      const maxScroll = Math.max(1, el.offsetHeight - window.innerHeight)
      const p = Math.min(1, Math.max(0, window.scrollY / maxScroll))
      scrollProgressRef.current = p
      applyScrollVisuals(p)

      if (p >= 0.975 && !triggeredRef.current) {
        triggeredRef.current = true
        onLaunchScanner()
      }
    }

    const handleScroll = () => {
      if (scrollFrameRef.current === null) {
        scrollFrameRef.current = requestAnimationFrame(updateScrollProgress)
      }
    }

    window.addEventListener('scroll', handleScroll, { passive: true })
    return () => {
      window.removeEventListener('scroll', handleScroll)
      if (scrollFrameRef.current !== null) {
        cancelAnimationFrame(scrollFrameRef.current)
        scrollFrameRef.current = null
      }
      if (autoScrollAnimRef.current !== null) {
        cancelAnimationFrame(autoScrollAnimRef.current)
        autoScrollAnimRef.current = null
      }
    }
  }, [applyScrollVisuals, onLaunchScanner])

  const advanceToWorkspace = () => {
    if (triggeredRef.current || isAutoAdvancingRef.current) return
    if (reduceMotion) {
      triggeredRef.current = true
      onLaunchScanner()
      return
    }
    if (autoScrollAnimRef.current !== null) {
      cancelAnimationFrame(autoScrollAnimRef.current)
      autoScrollAnimRef.current = null
    }
    isAutoAdvancingRef.current = true
    const startP = scrollProgressRef.current
    const durationMs = 4800
    const startTime = performance.now()
    const easeInOutSine = (t: number) => -(Math.cos(Math.PI * t) - 1) / 2

    const step = (now: number) => {
      if (triggeredRef.current) {
        autoScrollAnimRef.current = null
        return
      }
      const elapsed = now - startTime
      const t = Math.min(1, elapsed / durationMs)
      const p = startP + (1 - startP) * easeInOutSine(t)
      scrollProgressRef.current = p
      applyScrollVisuals(p)

      if (t < 1) {
        autoScrollAnimRef.current = requestAnimationFrame(step)
      } else {
        autoScrollAnimRef.current = null
        triggeredRef.current = true
        onLaunchScanner()
      }
    }
    autoScrollAnimRef.current = requestAnimationFrame(step)
  }

  const handleImmediateNav = (fn: () => void) => {
    if (triggeredRef.current) return
    triggeredRef.current = true
    fn()
  }

  return (
    <motion.div
      ref={scrollTrackRef}
      exit={{ opacity: 0, transition: { duration: reduceMotion ? 0.01 : 0.38, ease: [0.16, 1, 0.3, 1] } }}
      style={
        isPresent
          ? {
              position: 'relative',
              width: '100%',
              height: '320vh',
              backgroundColor: 'transparent',
              userSelect: 'none',
              pointerEvents: 'auto',
            }
          : {
              position: 'fixed',
              inset: 0,
              zIndex: 40,
              width: '100%',
              height: '100vh',
              backgroundColor: 'transparent',
              userSelect: 'none',
              pointerEvents: 'none',
            }
      }
    >
      {/* Fixed Full-Viewport 3D Stage — Leaves flow cleanly and fades via pure GPU opacity */}
      <motion.section
        initial={{ opacity: 0 }}
        animate={isPresent ? { opacity: 1 } : { opacity: 0 }}
        transition={{ duration: reduceMotion ? 0.01 : 0.38, ease: [0.16, 1, 0.3, 1] }}
        className="fixed inset-0 z-40 w-screen h-[100dvh] overflow-hidden bg-black"
        style={{
          pointerEvents: isPresent ? 'auto' : 'none',
          willChange: 'opacity',
        }}
      >
        {/* Full-Screen 3D Interactive Layer (pauses WebGL loop immediately on exit) */}
        <GuardianCanvas scrollProgressRef={scrollProgressRef} paused={!isPresent} />

        {/* Restrained framing; the product remains the focus until the workspace takes over. */}
        <div
          style={{
            position: 'absolute',
            inset: 0,
            pointerEvents: 'none',
            background:
              'radial-gradient(circle at 50% 48%, rgba(255,255,255,0.025) 0%, rgba(0,0,0,0) 42%, rgba(0,0,0,0.55) 82%, rgba(0,0,0,0.9) 100%)',
          }}
        />

        {/* Floating Transparent Top Navbar */}
        <header
          ref={headerRef}
          className="absolute top-0 left-0 right-0 z-20 flex items-center justify-between sm:grid sm:grid-cols-[1fr_auto_1fr] px-4 py-4 sm:px-[clamp(20px,4vw,52px)] sm:py-[26px] bg-transparent gap-2"
        >
          <div className="flex items-center gap-2 shrink-0">
            <svg width="26" height="26" viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg" aria-label="VeriLabel Shield Logo">
              <path
                d="M16 3L27 7.5V15.5C27 22.2 22.3 27.6 16 29.5C9.7 27.6 5 22.2 5 15.5V7.5L16 3Z"
                stroke="#FFFFFF"
                strokeWidth="1.5"
                strokeLinejoin="round"
              />
              <path
                d="M9.5 16C11.3 13 13.5 11.5 16 11.5C18.5 11.5 20.7 13 22.5 16C20.7 19 18.5 20.5 16 20.5C13.5 20.5 11.3 19 9.5 16Z"
                stroke="#FFFFFF"
                strokeWidth="1.35"
              />
              <circle cx="16" cy="16" r="2" fill="#FFFFFF" />
            </svg>
            <span className="sm:hidden text-[15px] tracking-[0.02em] select-none">
              <span className="font-['Outfit'] font-medium text-zinc-100">Safe</span>
              <span className="font-['Syne'] font-extrabold bg-gradient-to-r from-emerald-300 via-teal-200 to-white bg-clip-text text-transparent">
                EATS
              </span>
            </span>
          </div>

          <div
            className="hidden sm:flex items-baseline justify-center text-[1.25rem] tracking-[0.04em] select-none drop-shadow-[0_2px_14px_rgba(52,211,153,0.22)]"
          >
            <span className="font-['Outfit'] font-medium text-zinc-100">Safe</span>
            <span className="font-['Syne'] font-extrabold bg-gradient-to-r from-emerald-300 via-teal-200 to-white bg-clip-text text-transparent">
              EATS
            </span>
          </div>

          <div className="flex justify-end items-center gap-1.5 sm:gap-2.5 shrink-0">
            <button
              onClick={() => handleImmediateNav(onOpenScanner)}
              className="rounded-full border border-white/25 bg-[#0c0c0e]/75 px-3 py-1.5 sm:px-[18px] sm:py-[9px] text-[11px] sm:text-[0.78rem] font-medium tracking-[0.03em] text-zinc-200 backdrop-blur-md transition-all hover:border-white/50 whitespace-nowrap"
            >
              <span className="sm:hidden">Scanner</span>
              <span className="hidden sm:inline">Open Scanner</span>
            </button>
            <button
              onClick={() => handleImmediateNav(onOpenAllergenProfile)}
              className="rounded-full border border-white bg-white px-3 py-1.5 sm:px-[18px] sm:py-[9px] text-[11px] sm:text-[0.78rem] font-semibold tracking-[0.02em] text-black transition-all hover:bg-zinc-200 whitespace-nowrap"
            >
              <span className="sm:hidden">Profile</span>
              <span className="hidden sm:inline">Allergen Profile</span>
            </button>
          </div>
        </header>

        {/* Split Display Typography Flanking the 3D Scene */}
        <div
          className="absolute inset-0 z-10 pointer-events-none flex flex-col items-center justify-between px-5 pt-[76px] pb-[145px] sm:grid sm:grid-cols-[1fr_minmax(380px,36vw)_1fr] sm:items-center sm:py-0 sm:px-[clamp(24px,4vw,64px)]"
        >
          <h1
            ref={leftLabelRef}
            className="font-display m-0 text-[1.45rem] sm:text-[clamp(1.9rem,3.6vw,3.9rem)] font-light tracking-[0.2em] sm:tracking-[0.22em] text-white leading-none sm:justify-self-center sm:text-center"
            style={{ willChange: 'transform, opacity' }}
          >
            ALLERGEN
          </h1>

          <div className="hidden sm:block" />

          <h1
            ref={rightLabelRef}
            className="font-display m-0 text-[1.45rem] sm:text-[clamp(1.9rem,3.6vw,3.9rem)] font-light tracking-[0.2em] sm:tracking-[0.22em] text-white leading-none pl-[0.2em] sm:pl-[0.22em] sm:justify-self-center sm:text-center"
            style={{ willChange: 'transform, opacity' }}
          >
            CHECK
          </h1>
        </div>

        {/* Bottom-centre action: follows native scroll rather than forcing a scripted sequence. */}
        <div
          ref={ctaWrapRef}
          className="bottom-5 sm:bottom-[clamp(30px,5.5vh,56px)] gap-2 sm:gap-3"
          style={{
            position: 'absolute',
            left: '50%',
            transform: 'translate3d(-50%, 0, 0)',
            zIndex: 20,
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            textAlign: 'center',
            width: '100%',
            maxWidth: '520px',
            padding: '0 20px',
            willChange: 'transform, opacity',
          }}
        >
          <button
            type="button"
            onClick={advanceToWorkspace}
            style={{
              background: '#FFFFFF',
              color: '#000000',
              border: 'none',
              borderRadius: '999px',
              padding: '14px 28px',
              fontSize: '0.92rem',
              fontWeight: 600,
              letterSpacing: '0.04em',
              cursor: 'pointer',
              boxShadow: '0 8px 24px rgba(0, 0, 0, 0.5)',
              transition: 'transform 160ms ease, background-color 160ms ease',
            }}
          >
            Enter workspace
          </button>
        </div>

        {/* Foil-dark handoff veil; the real workspace resolves beneath it at the end of the camera move. */}
        <div
          ref={portalRef}
          style={{
            position: 'absolute',
            inset: 0,
            zIndex: 35,
            pointerEvents: 'none',
            background:
              'radial-gradient(ellipse at 50% 58%, rgba(10, 12, 16, 0) 0%, rgba(10, 12, 16, 0.18) 28%, rgba(8, 9, 12, 0.86) 68%, #08080A 100%)',
            opacity: 0,
          }}
        />
      </motion.section>
    </motion.div>
  )
}
