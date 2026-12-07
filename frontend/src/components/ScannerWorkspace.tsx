import React, { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { motion } from 'framer-motion'
import { getPrefetchedAllergens } from '../utils/prefetch'
import {
  Upload,
  Camera,
  Barcode,
  ChevronDown,
  Plus,
  Search,
  Trash2,
  BarChart3,
  Pencil,
  FileDown,
  X,
  ClipboardPaste,
  RotateCcw,
  Check,
  Eye,
  AlertTriangle,
  FileText,
  Download,
} from 'lucide-react'

interface TokenBox {
  id: number
  word: string
  clean_word: string
  x: number
  y: number
  width: number
  height: number
  confidence: number
  kind: 'allergen' | 'precautionary' | 'date' | 'formula' | 'uncertain' | 'normal'
}

interface MergedBox {
  id: string
  x: number
  y: number
  width: number
  height: number
  kind: TokenBox['kind']
  words: string[]
}

interface MatchRule {
  category_key: string
  category_name: string
  matched_term: string
  canonical_synonym: string
  match_type: string
  confidence_score: number
  evidence_context: string
  severity: string
  clinical_note: string
}

interface ScannerWorkspaceProps {
  initialView: 'scanner' | 'profile'
  onBackToHero: () => void
}

const ALL_ALLERGENS: Array<{ key: string; label: string }> = [
  { key: 'peanuts', label: 'Peanut' },
  { key: 'milk', label: 'Milk' },
  { key: 'wheat_gluten', label: 'Gluten' },
  { key: 'soy', label: 'Soy' },
  { key: 'crustaceans', label: 'Shellfish' },
  { key: 'eggs', label: 'Eggs' },
  { key: 'tree_nuts', label: 'Tree Nuts' },
  { key: 'fish', label: 'Fish' },
  { key: 'molluscs', label: 'Molluscs' },
  { key: 'sesame', label: 'Sesame' },
  { key: 'mustard', label: 'Mustard' },
  { key: 'celery', label: 'Celery' },
  { key: 'lupin', label: 'Lupin' },
  { key: 'sulfites', label: 'Sulfites' },
  { key: 'buckwheat', label: 'Buckwheat' },
  { key: 'pine_nut', label: 'Pine Nut' },
  { key: 'kiwi', label: 'Kiwi' },
  { key: 'mango', label: 'Mango' },
  { key: 'peach', label: 'Peach' },
  { key: 'apple', label: 'Apple' },
  { key: 'orange', label: 'Orange' },
  { key: 'banana', label: 'Banana' },
  { key: 'tomato', label: 'Tomato' },
  { key: 'yam', label: 'Yam' },
  { key: 'matsutake', label: 'Matsutake' },
  { key: 'pork', label: 'Pork' },
  { key: 'beef', label: 'Beef' },
  { key: 'chicken', label: 'Chicken' },
  { key: 'gelatin', label: 'Gelatin' },
  { key: 'legumes', label: 'Legumes' },
  { key: 'corn', label: 'Corn' },
  { key: 'carmine', label: 'Carmine' },
  { key: 'coconut', label: 'Coconut' },
]

const CATEGORY_LABEL_MAP: Record<string, string> = Object.fromEntries(
  ALL_ALLERGENS.map((item) => [item.key, item.label])
)

function toTitleCase(str: string): string {
  return str
    .split(/\s+/)
    .map((w) => (w.length ? w[0].toUpperCase() + w.slice(1).toLowerCase() : w))
    .join(' ')
}

function shortCategoryName(categoryName: string, key: string): string {
  if (CATEGORY_LABEL_MAP[key]) return CATEGORY_LABEL_MAP[key]
  return categoryName.split('/')[0].trim()
}

function resolveProfileKey(categoryNames: string[] = [], explicitKey?: string | null): string | null {
  if (explicitKey === 'custom') return 'custom'
  if (explicitKey && CATEGORY_LABEL_MAP[explicitKey]) return explicitKey
  return (
    ALL_ALLERGENS.find((allergen) =>
      categoryNames.some((category) => {
        const normalizedCategory = category.toLowerCase().replace(/[^a-z]/g, '')
        const normalizedLabel = allergen.label.toLowerCase().replace(/[^a-z]/g, '')
        const normalizedKey = allergen.key.toLowerCase().replace(/[^a-z]/g, '')
        return (
          normalizedCategory.includes(normalizedLabel) ||
          normalizedLabel.includes(normalizedCategory) ||
          normalizedCategory.includes(normalizedKey) ||
          normalizedKey.includes(normalizedCategory)
        )
      })
    )?.key || null
  )
}

function matchFlaggedTokenIndices(boxes: TokenBox[], phrases: string[]): Set<number> {
  const matched = new Set<number>()
  if (!boxes.length || !phrases.length) return matched

  const normTokens = boxes.map((b) => b.clean_word.toLowerCase().replace(/[^a-z0-9]/g, ''))
  const subTokens = boxes.map((b) =>
    b.clean_word
      .toLowerCase()
      .split(/[^a-z0-9]+/)
      .filter(Boolean)
  )

  for (const rawPhrase of phrases) {
    const cleanPhrase = rawPhrase.split('≈')[0].trim().toLowerCase()
    const phraseWords = cleanPhrase
      .split(/\s+/)
      .map((w) => w.replace(/[^a-z0-9]/g, ''))
      .filter(Boolean)
    if (!phraseWords.length) continue

    const n = phraseWords.length
    if (n === 1) {
      const target = phraseWords[0]
      for (let i = 0; i < normTokens.length; i++) {
        const tok = normTokens[i]
        if (tok === target || subTokens[i].includes(target) || (target.length >= 5 && tok.includes(target))) {
          matched.add(i)
        }
      }
    } else {
      const joined = phraseWords.join('')
      for (let i = 0; i < normTokens.length; i++) {
        if (i <= normTokens.length - n) {
          let seqMatch = true
          for (let k = 0; k < n; k++) {
            if (normTokens[i + k] !== phraseWords[k]) {
              seqMatch = false
              break
            }
          }
          if (seqMatch) {
            for (let k = 0; k < n; k++) matched.add(i + k)
            continue
          }
        }
        if (joined.length >= 6 && normTokens[i].includes(joined)) {
          matched.add(i)
        }
      }
    }
  }
  return matched
}

function mergeLineBoxes(boxes: TokenBox[]): MergedBox[] {
  const active = boxes.filter((b) => b.kind !== 'normal' && b.width > 1 && b.height > 2)
  if (!active.length) return []

  // Compute median height to clamp/guard against occasional multi-line Tesseract outlier boxes
  const heights = active.map((b) => b.height).sort((a, b) => a - b)
  const medianH = heights[Math.floor(heights.length / 2)] || 24
  const normalized = active.map((b) =>
    b.height > Math.max(48, medianH * 2.2) ? { ...b, height: Math.round(medianH * 1.25) } : b
  )

  // Group into horizontal text lines by vertical center, then sort left-to-right within each line
  const byY = [...normalized].sort((a, b) => a.y + a.height / 2 - (b.y + b.height / 2))
  const lines: TokenBox[][] = []
  for (const box of byY) {
    const cy = box.y + box.height / 2
    const targetLine = lines.find((line) => {
      const ref = line[0]
      const refCy = ref.y + ref.height / 2
      return Math.abs(cy - refCy) <= Math.min(box.height, ref.height) * 0.6
    })
    if (targetLine) {
      targetLine.push(box)
    } else {
      lines.push([box])
    }
  }

  const merged: MergedBox[] = []
  for (const line of lines) {
    line.sort((a, b) => a.x - b.x)
    for (const box of line) {
      const prev = merged[merged.length - 1]
      const prevCy = prev ? prev.y + prev.height / 2 : 0
      const boxCy = box.y + box.height / 2
      const sameRow = prev && Math.abs(boxCy - prevCy) <= Math.min(box.height, prev.height) * 0.6
      const horizGap = prev ? box.x - (prev.x + prev.width) : 9999
      const closeHorizontal =
        prev && box.x >= prev.x - 4 && horizGap <= Math.max(18, Math.min(prev.height, box.height) * 0.95)
      if (prev && prev.kind === box.kind && sameRow && closeHorizontal) {
        const nextRight = Math.max(prev.x + prev.width, box.x + box.width)
        const nextBottom = Math.max(prev.y + prev.height, box.y + box.height)
        prev.y = Math.min(prev.y, box.y)
        prev.width = nextRight - prev.x
        prev.height = nextBottom - prev.y
        prev.words.push(box.clean_word.toLowerCase())
      } else {
        merged.push({
          id: `${box.id}-${box.kind}`,
          x: box.x,
          y: box.y,
          width: box.width,
          height: box.height,
          kind: box.kind,
          words: [box.clean_word.toLowerCase()],
        })
      }
    }
  }
  return merged
}

export const ScannerWorkspace: React.FC<ScannerWorkspaceProps> = ({ initialView, onBackToHero }) => {
  const [topNav, setTopNav] = useState<'scanner' | 'history' | 'allergens'>(
    initialView === 'profile' ? 'allergens' : 'scanner'
  )
  const [inspectorTab, setInspectorTab] = useState<'original' | 'preprocessed' | 'overlay' | 'text'>('overlay')

  const [selectedAllergens, setSelectedAllergens] = useState<string[]>(['peanuts', 'milk'])
  const [enableFuzzy, setEnableFuzzy] = useState(true)
  const [fuzzyThreshold, setFuzzyThreshold] = useState(84)
  const [enableExpiry, setEnableExpiry] = useState(true)

  const [scanResult, setScanResult] = useState<any>(null)
  const [scanning, setScanning] = useState(false)
  const [scanError, setScanError] = useState<string | null>(null)
  const [hoveredTerm, setHoveredTerm] = useState<string | null>(null)
  const [highlightedAllergenKey, setHighlightedAllergenKey] = useState<string | null>(null)
  const [editingOcr, setEditingOcr] = useState(false)
  const [manualText, setManualText] = useState('')
  const [dragOver, setDragOver] = useState(false)
  const [barcodeValue, setBarcodeValue] = useState('')
  const [barcodeBusy, setBarcodeBusy] = useState(false)

  // Profile selector & SQLite state
  const [profiles, setProfiles] = useState<Array<{ name: string; allergens: string[]; custom_keywords: string[] }>>([
    { name: 'Default Profile', allergens: ['peanuts', 'milk'], custom_keywords: [] },
  ])
  const [activeProfileName, setActiveProfileName] = useState('Default Profile')
  const [customKeywords, setCustomKeywords] = useState<string[]>([])
  const [newCustomKeyword, setNewCustomKeyword] = useState('')
  const [profileMenuOpen, setProfileMenuOpen] = useState(false)
  const [creatingProfile, setCreatingProfile] = useState(false)
  const [newProfileName, setNewProfileName] = useState('')
  const [profileStatus, setProfileStatus] = useState('Saved on this device')

  // Camera capture modal state
  const [cameraOpen, setCameraOpen] = useState(false)
  const [cameraError, setCameraError] = useState<string | null>(null)
  const videoRef = useRef<HTMLVideoElement>(null)
  const streamRef = useRef<MediaStream | null>(null)

  // History & Dictionary state
  const [historyRows, setHistoryRows] = useState<any[]>([])
  const [selectedHistoryId, setSelectedHistoryId] = useState<number | null>(null)
  const [selectedHistoryDetail, setSelectedHistoryDetail] = useState<any | null>(null)
  const [historyDetailLoading, setHistoryDetailLoading] = useState(false)
  const [historySearch, setHistorySearch] = useState('')
  const [historyVerdictFilter, setHistoryVerdictFilter] = useState('ALL')
  const [historyImageMode, setHistoryImageMode] = useState<'overlay' | 'original'>('overlay')
  const [historyTextMode, setHistoryTextMode] = useState<'highlighted' | 'raw'>('highlighted')
  const [benchmarkData, setBenchmarkData] = useState<any>(null)
  const [taxQuery, setTaxQuery] = useState('')
  const [taxResults, setTaxResults] = useState<any[]>([])
  const [newSynCat, setNewSynCat] = useState('milk')
  const [newSynTerm, setNewSynTerm] = useState('')

  const fileInputRef = useRef<HTMLInputElement>(null)
  const barcodeFileInputRef = useRef<HTMLInputElement>(null)
  const profileGridRef = useRef<HTMLDivElement>(null)
  const profilePillRefs = useRef<Record<string, HTMLButtonElement | null>>({})

  useLayoutEffect(() => {
    window.scrollTo(0, 0)
  }, [])

  const stopCameraStream = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop())
      streamRef.current = null
    }
  }, [])

  useEffect(() => {
    let active = true
    getPrefetchedAllergens().then((d) => {
      if (!active || !d?.profiles) return
      const incoming: Array<{ name: string; allergens: string[]; custom_keywords: string[] }> = Array.isArray(d.profiles)
        ? d.profiles.map((p: any) => ({ name: p.name, allergens: p.allergens || [], custom_keywords: p.custom_keywords || [] }))
        : Object.entries(d.profiles).map(([name, val]: [string, any]) => ({
            name,
            allergens: Array.isArray(val?.allergens) ? val.allergens : [],
            custom_keywords: Array.isArray(val?.custom_keywords) ? val.custom_keywords : [],
          }))
      if (!incoming.length) return
      setProfiles((prev) => {
        const seen = new Set(prev.map((p) => p.name))
        return [...prev, ...incoming.filter((p) => !seen.has(p.name))]
      })
    })
    return () => {
      active = false
      stopCameraStream()
    }
  }, [stopCameraStream])

  useEffect(() => {
    if (cameraOpen && videoRef.current && streamRef.current) {
      videoRef.current.srcObject = streamRef.current
    }
  }, [cameraOpen])

  const openCamera = async () => {
    setCameraOpen(true)
    setCameraError(null)
    setScanError(null)
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' } })
      streamRef.current = stream
      if (videoRef.current) {
        videoRef.current.srcObject = stream
      }
    } catch {
      setCameraError(
        'Camera not accessible or permission denied. Upload an image, drag & drop a label, or press ⌘V / Ctrl+V to paste.'
      )
    }
  }

  const runScan = useCallback(
    async (file: File) => {
      const isValidImg = file.type.startsWith('image/') || /\.(png|jpe?g|webp|bmp|tiff?|heic|heif)$/i.test(file.name)
      setScanResult(null)
      setManualText('')
      setEditingOcr(false)
      setHoveredTerm(null)
      setHighlightedAllergenKey(null)
      if (!isValidImg) {
        setScanError('Unsupported file format. Please upload a PNG, JPG, WEBP, or HEIC food label image.')
        return
      }
      setScanning(true)
      setScanError(null)
      try {
        const fd = new FormData()
        fd.append('allergens', JSON.stringify(selectedAllergens))
        fd.append('custom_keywords', JSON.stringify(customKeywords))
        fd.append('profile_name', activeProfileName)
        fd.append('enable_fuzzy', String(enableFuzzy))
        fd.append('fuzzy_threshold', String(fuzzyThreshold))
        fd.append('enable_expiry', String(enableExpiry))
        fd.append('file', file)

        const resp = await fetch('/api/scan', { method: 'POST', body: fd })
        const data = await resp.json().catch(() => null)
        if (!resp.ok || !data) {
          throw new Error(data?.error || `Scan request failed (${resp.status})`)
        }
        setScanResult(data)
        setManualText(data?.ocr_stats?.full_text || '')
      } catch (err: any) {
        setScanError(err?.message || 'Could not scan label image. Verify the backend server is running.')
      } finally {
        setScanning(false)
      }
    },
    [selectedAllergens, customKeywords, activeProfileName, enableFuzzy, fuzzyThreshold, enableExpiry]
  )

  const applyBarcodeResult = useCallback((data: any, sourceImage?: string) => {
    const product = data?.product
    const analysis = data?.analysis
    if (!data?.decoded && !product?.barcode) {
      throw new Error(data?.message || 'No EAN-13 or UPC-A barcode was detected. Use a sharp, straight-on photo with the full code visible.')
    }
    if (product?.status !== 'success' || !analysis) {
      throw new Error(product?.message || `Barcode ${data?.decoded || product?.barcode} was read, but no ingredient record was found to screen.`)
    }

    const ingredientText = product.ingredients_text || ''
    const evidenceImage = sourceImage || data.annotated_image || null
    setScanResult({
      scan_id: data.scan_id,
      product_name: `${product.product_name || 'Barcode product'}${product.brands ? ` · ${product.brands}` : ''}`,
      verdict: analysis.verdict,
      status_color: analysis.status_color,
      summary: analysis.summary,
      matches: analysis.matches || [],
      precautionary: analysis.precautionary || [],
      contradictions: analysis.contradictions || [],
      uncertainty_reasons: analysis.uncertainty_reasons || [],
      flagged_words: analysis.flagged_words || [],
      precautionary_words: analysis.precautionary_words || [],
      zones: analysis.zones || {},
      chemical_formulas: analysis.chemical_formulas || [],
      highlighted_html: data.highlighted_html || '',
      date_stats: analysis.date_stats || {},
      quality_stats: { score: 100, status: product.source || 'Barcode catalog', issues: [] },
      ocr_stats: {
        full_text: ingredientText,
        total_words: ingredientText.trim().split(/\s+/).filter(Boolean).length,
        avg_confidence: 100,
        raw_avg_confidence: 100,
        confidence_label: `Barcode ${product.barcode || data.decoded} · ${product.source || 'catalog'}`,
        selected_variant: 'barcode_catalog',
        is_uncertain: false,
      },
      token_boxes: [],
      original_image: evidenceImage,
      evidence_image: evidenceImage,
      image_width: data.image_width,
      image_height: data.image_height,
      barcode: product.barcode || data.decoded,
      barcode_product: product,
    })
    setManualText(ingredientText)
    setEditingOcr(false)
    setHoveredTerm(null)
    setHighlightedAllergenKey(null)
    setInspectorTab(evidenceImage ? 'original' : 'text')
    setBarcodeValue(product.barcode || data.decoded || '')
  }, [])

  const runBarcodeImageScan = useCallback(
    async (file: File) => {
      const isValidImage = file.type.startsWith('image/') || /\.(png|jpe?g|webp|bmp|tiff?|heic|heif)$/i.test(file.name)
      if (!isValidImage) {
        setScanError('Barcode reading needs an image file: PNG, JPG, WEBP, HEIC, BMP, or TIFF.')
        return
      }
      setBarcodeBusy(true)
      setScanning(true)
      setScanError(null)
      try {
        const fd = new FormData()
        fd.append('file', file)
        fd.append('allergens', JSON.stringify(selectedAllergens))
        fd.append('custom_keywords', JSON.stringify(customKeywords))
        fd.append('profile_name', activeProfileName)
        const resp = await fetch('/api/barcode-image', { method: 'POST', body: fd })
        const data = await resp.json().catch(() => null)
        if (!resp.ok || !data) throw new Error(data?.error || `Barcode scan failed (${resp.status})`)
        applyBarcodeResult(data)
      } catch (err: any) {
        setScanError(err?.message || 'Could not read that barcode image.')
      } finally {
        setBarcodeBusy(false)
        setScanning(false)
      }
    },
    [activeProfileName, applyBarcodeResult, customKeywords, selectedAllergens]
  )

  const lookupBarcode = useCallback(async () => {
    const code = barcodeValue.replace(/[^0-9]/g, '')
    if (code.length < 8 || code.length > 14) {
      setScanError('Enter a valid 8–14 digit product barcode.')
      return
    }
    setBarcodeBusy(true)
    setScanning(true)
    setScanError(null)
    try {
      const params = new URLSearchParams({
        allergens: selectedAllergens.join(','),
        custom_keywords: JSON.stringify(customKeywords),
        profile_name: activeProfileName,
      })
      const resp = await fetch(`/api/barcode/${code}?${params.toString()}`)
      const data = await resp.json().catch(() => null)
      if (!resp.ok || !data) throw new Error(data?.message || data?.error || `Barcode lookup failed (${resp.status})`)
      applyBarcodeResult({ ...data, decoded: code })
    } catch (err: any) {
      setScanError(err?.message || 'Could not look up that barcode.')
    } finally {
      setBarcodeBusy(false)
      setScanning(false)
    }
  }, [activeProfileName, applyBarcodeResult, barcodeValue, customKeywords, selectedAllergens])

  const captureCameraFrame = () => {
    const video = videoRef.current
    if (!video || !video.videoWidth) return
    const canvas = document.createElement('canvas')
    canvas.width = video.videoWidth
    canvas.height = video.videoHeight
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    ctx.drawImage(video, 0, 0)
    canvas.toBlob((blob) => {
      if (blob) {
        const f = new File([blob], 'camera_label_capture.png', { type: 'image/png' })
        stopCameraStream()
        setCameraOpen(false)
        void runScan(f)
      }
    }, 'image/png')
  }

  const liveReverify = useCallback(
    async (nextAllergens: string[], textOverride?: string, customOverride: string[] = customKeywords) => {
      const targetText = textOverride !== undefined ? textOverride : scanResult?.ocr_stats?.full_text || ''
      if (!targetText.trim()) return

      const avgConf = scanResult?.ocr_stats?.avg_confidence ?? 100
      const isLowConf = avgConf < 60.0 || Boolean(scanResult?.ocr_stats?.is_uncertain)
      setScanError(null)

      try {
        const resp = await fetch('/api/reverify', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            text: targetText,
            allergens: nextAllergens,
            custom_keywords: customOverride,
            enable_fuzzy: enableFuzzy,
            fuzzy_threshold: fuzzyThreshold,
            ocr_uncertain: textOverride !== undefined ? false : isLowConf,
            uncertain_reasons: textOverride !== undefined ? [] : scanResult?.uncertainty_reasons || [],
            log_history: textOverride !== undefined,
            source_type: scanResult ? 'Edited OCR Text' : 'Manual Text Check',
            product_name: scanResult?.product_name || 'Manual Ingredient Check',
            profile_name: activeProfileName,
          }),
        })
        const updated = await resp.json().catch(() => null)
        if (!resp.ok || !updated) throw new Error(updated?.error || 'Re-verification service unavailable.')

        setScanResult((prev: any) => {
          if (!prev) {
            return {
              product_name: 'Manual Ingredient Check',
              verdict: updated.verdict,
              summary: updated.summary,
              matches: updated.matches || [],
              precautionary: updated.precautionary || [],
              contradictions: updated.contradictions || [],
              flagged_words: updated.flagged_words || [],
              zones: updated.zones,
              chemical_formulas: updated.chemical_formulas || [],
              highlighted_html: updated.highlighted_html,
              date_stats: updated.date_stats,
              token_boxes: [],
              ocr_stats: {
                full_text: targetText,
                avg_confidence: 100,
                is_uncertain: false,
                total_words: targetText.trim().split(/\s+/).filter(Boolean).length,
              },
              quality_stats: { score: 100, status: 'Direct Text' },
              original_image: null,
            }
          }
          const boxes: TokenBox[] = prev.token_boxes || []
          const allergenIdxs = matchFlaggedTokenIndices(boxes, updated.flagged_words || [])
          const precIdxs = matchFlaggedTokenIndices(boxes, updated.precautionary_words || [])
          const updatedBoxes = boxes.map((tb: TokenBox, idx: number) => {
            if (allergenIdxs.has(idx)) return { ...tb, kind: 'allergen' as const }
            if (precIdxs.has(idx)) return { ...tb, kind: 'precautionary' as const }
            if (tb.kind === 'date' || tb.kind === 'formula') return tb
            if (tb.confidence < 60) return { ...tb, kind: 'uncertain' as const }
            return { ...tb, kind: 'normal' as const }
          })
          return {
            ...prev,
            verdict: updated.verdict,
            summary: updated.summary,
            matches: updated.matches || [],
            precautionary: updated.precautionary || [],
            contradictions: updated.contradictions || [],
            flagged_words: updated.flagged_words || [],
            zones: updated.zones,
            chemical_formulas: updated.chemical_formulas || [],
            highlighted_html: updated.highlighted_html || prev.highlighted_html,
            date_stats: updated.date_stats || prev.date_stats,
            ocr_stats:
              textOverride !== undefined
                ? {
                    ...prev.ocr_stats,
                    full_text: targetText,
                    avg_confidence: 100,
                    is_uncertain: false,
                    total_words: targetText.trim().split(/\s+/).filter(Boolean).length,
                  }
                : prev.ocr_stats,
            token_boxes: updatedBoxes,
          }
        })
      } catch (err: any) {
        setScanError(err?.message || 'Unable to verify text right now. Check backend server connection.')
      }
    },
    [scanResult, customKeywords, enableFuzzy, fuzzyThreshold, activeProfileName]
  )

  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      if (topNav !== 'scanner') return
      const activeTag = (document.activeElement?.tagName || '').toLowerCase()
      if (activeTag === 'input' || activeTag === 'textarea' || activeTag === 'select') return

      const items = e.clipboardData?.items
      if (items) {
        for (const item of Array.from(items)) {
          if (item.type.startsWith('image/')) {
            const pastedFile = item.getAsFile()
            if (pastedFile) {
              e.preventDefault()
              void runScan(pastedFile)
              return
            }
          }
        }
      }
      const pastedText = e.clipboardData?.getData('text/plain')?.trim()
      if (pastedText && !editingOcr) {
        setManualText(pastedText)
        void liveReverify(selectedAllergens, pastedText)
      }
    }
    window.addEventListener('paste', onPaste)
    return () => window.removeEventListener('paste', onPaste)
  }, [topNav, editingOcr, selectedAllergens, runScan, liveReverify])

  const resetScan = () => {
    stopCameraStream()
    setCameraOpen(false)
    setEditingOcr(false)
    setScanResult(null)
    setManualText('')
    setScanError(null)
    setHoveredTerm(null)
    setHighlightedAllergenKey(null)
  }

  const applyAllergenSelection = (next: string[], presetName?: string, nextCustomKeywords?: string[]) => {
    setSelectedAllergens(next)
    const keywords = nextCustomKeywords ?? customKeywords
    if (nextCustomKeywords) setCustomKeywords(nextCustomKeywords)
    if (presetName) {
      setActiveProfileName(presetName)
      setProfileStatus('Saved on this device')
      setProfileMenuOpen(false)
    } else {
      setProfileStatus('Unsaved changes')
    }
    liveReverify(next, undefined, keywords)
  }

  const toggleAllergen = (key: string) => {
    const next = selectedAllergens.includes(key)
      ? selectedAllergens.filter((k) => k !== key)
      : [...selectedAllergens, key]
    applyAllergenSelection(next)
  }

  const saveCurrentProfile = async (nameOverride?: string) => {
    const targetName = (nameOverride || activeProfileName).trim()
    if (!targetName) return
    setProfiles((prev) => {
      const filtered = prev.filter((p) => p.name !== targetName)
      return [{ name: targetName, allergens: [...selectedAllergens], custom_keywords: [...customKeywords] }, ...filtered]
    })
    setActiveProfileName(targetName)
    try {
      await fetch('/api/profiles', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name: targetName, allergens: selectedAllergens, custom_keywords: customKeywords }),
      })
      setProfileStatus('Saved on this device')
    } catch {
      setProfileStatus('Saved on this device')
    }
  }

  const addCustomKeyword = () => {
    const cleaned = newCustomKeyword.trim().replace(/\s+/g, ' ')
    if (cleaned.length < 2) {
      setScanError('Enter at least two characters for a personal ingredient watch term.')
      return
    }
    if (customKeywords.some((keyword) => keyword.toLowerCase() === cleaned.toLowerCase())) {
      setNewCustomKeyword('')
      return
    }
    const next = [...customKeywords, cleaned]
    setCustomKeywords(next)
    setNewCustomKeyword('')
    setProfileStatus('Unsaved changes')
    void liveReverify(selectedAllergens, undefined, next)
  }

  const removeCustomKeyword = (keyword: string) => {
    const next = customKeywords.filter((item) => item !== keyword)
    setCustomKeywords(next)
    setProfileStatus('Unsaved changes')
    if (highlightedAllergenKey === 'custom') clearAllergenFocus()
    void liveReverify(selectedAllergens, undefined, next)
  }

  const handleDownloadPdf = async () => {
    if (!scanResult) return
    try {
      const resp = await fetch('/api/report-pdf', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          product_name: scanResult.product_name,
          analysis_result: {
            verdict: scanResult.verdict,
            summary: scanResult.summary,
            matches: scanResult.matches,
            precautionary: scanResult.precautionary,
            uncertainty_reasons: scanResult.uncertainty_reasons,
            zones: scanResult.zones,
          },
          ocr_stats: scanResult.ocr_stats,
          quality_stats: scanResult.quality_stats,
          date_stats: scanResult.date_stats,
          evidence_image: scanResult.evidence_image || scanResult.original_image || '',
        }),
      })
      if (!resp.ok) throw new Error('Could not generate PDF report.')
      const blob = await resp.blob()
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download = `safeeats_audit_${scanResult.product_name.replace(/\s+/g, '_').slice(0, 28)}.pdf`
      a.click()
      URL.revokeObjectURL(url)
    } catch (err: any) {
      setScanError(err?.message || 'PDF report export unavailable.')
    }
  }

  const normalizedVerdict:
    | 'READY'
    | 'POTENTIAL_ALLERGEN_DETECTED'
    | 'CROSS_CONTAMINATION_RISK'
    | 'NO_MATCH_IN_EXTRACTED_TEXT'
    | 'UNABLE_TO_VERIFY' = useMemo(() => {
    if (!scanResult) return 'READY'
    const v = scanResult.verdict
    const avgConf = scanResult?.ocr_stats?.avg_confidence ?? 100
    if (v === 'POTENTIAL_ALLERGEN_DETECTED') return 'POTENTIAL_ALLERGEN_DETECTED'
    if (v === 'UNABLE_TO_VERIFY' || avgConf < 60.0) return 'UNABLE_TO_VERIFY'
    if (v === 'CROSS_CONTAMINATION_RISK') return 'CROSS_CONTAMINATION_RISK'
    return 'NO_MATCH_IN_EXTRACTED_TEXT'
  }, [scanResult])

  const hasProfileAdvisory = Boolean(
    scanResult?.precautionary?.some((p: any) => p?.affects_profile)
  )

  const avgConfidence: number = scanResult?.ocr_stats?.avg_confidence ?? 0
  const isLowConf = Boolean(scanResult) && avgConfidence < 60.0
  const chemicalFormulae: Array<any> = scanResult?.chemical_formulas || []

  const mergedSvgBoxes = useMemo(() => mergeLineBoxes(scanResult?.token_boxes || []), [scanResult])
  const historySvgBoxes = useMemo(
    () => mergeLineBoxes(selectedHistoryDetail?.token_boxes || []),
    [selectedHistoryDetail]
  )

  const getOverlayMatch = useCallback(
    (words: string[]): MatchRule | null => {
      const normalizedWords = words.map((word) => word.toLowerCase().replace(/[^a-z0-9]/g, '')).filter(Boolean)
      if (!normalizedWords.length) return null

      let bestMatch: MatchRule | null = null
      let bestScore = 0
      for (const match of (scanResult?.matches || []) as MatchRule[]) {
          const matchWords = match.matched_term
            .split('≈')[0]
            .toLowerCase()
            .split(/\s+/)
            .map((word: string) => word.replace(/[^a-z0-9]/g, ''))
            .filter(Boolean)
          const score = matchWords.reduce((total: number, matchWord: string) => {
            const isMatch = normalizedWords.some(
              (boxWord) => boxWord === matchWord || boxWord.includes(matchWord) || matchWord.includes(boxWord)
            )
            return total + (isMatch ? (normalizedWords.includes(matchWord) ? 3 : 1) : 0)
          }, 0)
          if (score > bestScore) {
            bestMatch = match
            bestScore = score
          }
      }
      return bestMatch
    },
    [scanResult?.matches]
  )

  const getOverlayPrecautionary = useCallback(
    (words: string[]): { term: string; categoryKey: string | null } | null => {
      const normalizedWords = words.map((word) => word.toLowerCase().replace(/[^a-z0-9]/g, '')).filter(Boolean)
      if (!normalizedWords.length) return null

      let best: { term: string; categoryKey: string | null } | null = null
      let bestScore = 0
      for (const advisory of scanResult?.precautionary || []) {
        const terms: string[] = Array.isArray(advisory.matched_terms) ? advisory.matched_terms : []
        const categories: string[] = Array.isArray(advisory.affected_categories) ? advisory.affected_categories : []
        const explicitKey = Array.isArray(advisory.affected_category_keys)
          ? advisory.affected_category_keys[0]
          : advisory.category_key
        for (const term of terms) {
          const termWords = term.toLowerCase().split(/\s+/).map((word: string) => word.replace(/[^a-z0-9]/g, '')).filter(Boolean)
          const score = termWords.reduce(
            (total: number, termWord: string) =>
              total + (normalizedWords.some((boxWord) => boxWord === termWord || boxWord.includes(termWord) || termWord.includes(boxWord)) ? 1 : 0),
            0
          )
          if (score > bestScore) {
            bestScore = score
            best = { term, categoryKey: resolveProfileKey(categories, explicitKey) }
          }
        }
      }
      return bestScore > 0 ? best : null
    },
    [scanResult?.precautionary]
  )

  const focusAllergen = useCallback((match: MatchRule | null) => {
    if (!match) return
    setHoveredTerm(match.matched_term.split('≈')[0].trim())
    setHighlightedAllergenKey(match.category_key)
  }, [])

  const focusPrecautionaryEvidence = useCallback((evidence: { term: string; categoryKey: string | null } | null) => {
    if (!evidence) return
    setHoveredTerm(evidence.term)
    setHighlightedAllergenKey(evidence.categoryKey)
  }, [])

  const clearAllergenFocus = useCallback(() => {
    setHoveredTerm(null)
    setHighlightedAllergenKey(null)
  }, [])

  useEffect(() => {
    if (!highlightedAllergenKey) return
    const grid = profileGridRef.current
    const pill = profilePillRefs.current[highlightedAllergenKey]
    if (!grid || !pill) return

    const gridRect = grid.getBoundingClientRect()
    const pillRect = pill.getBoundingClientRect()
    const targetTop =
      grid.scrollTop + (pillRect.top - gridRect.top) - (grid.clientHeight - pillRect.height) / 2
    grid.scrollTo({ top: Math.max(0, targetTop), behavior: 'smooth' })
  }, [highlightedAllergenKey])

  const activeImageSrc =
    inspectorTab === 'preprocessed'
      ? scanResult?.threshold_image || scanResult?.original_image
      : scanResult?.original_image

  const selectHistoryRow = useCallback(async (row: any) => {
    const rowId = row?.id ?? row?.ID
    if (!rowId) return
    setSelectedHistoryId(rowId)
    setSelectedHistoryDetail(row)
    if (row?.has_image || !row?.evidence_image) {
      setHistoryDetailLoading(true)
      try {
        const resp = await fetch(`/api/history/${rowId}`)
        if (resp.ok) {
          const data = await resp.json()
          if (data?.record) {
            setSelectedHistoryDetail(data.record)
          }
        }
      } catch {
        // keep summary row data if detail fetch fails
      } finally {
        setHistoryDetailLoading(false)
      }
    }
  }, [])

  const handleDeleteHistoryRow = async (e: React.MouseEvent, rowId: number) => {
    e.stopPropagation()
    try {
      const resp = await fetch(`/api/history/${rowId}`, { method: 'DELETE' })
      if (resp.ok) {
        setHistoryRows((prev) => {
          const next = prev.filter((r) => (r.id ?? r.ID) !== rowId)
          if (selectedHistoryId === rowId) {
            if (next.length) {
              void selectHistoryRow(next[0])
            } else {
              setSelectedHistoryId(null)
              setSelectedHistoryDetail(null)
            }
          }
          return next
        })
      }
    } catch {
      // ignore
    }
  }

  const handleDownloadHistoryPdf = async (record: any) => {
    if (!record) return
    try {
      const resp = await fetch('/api/report-pdf', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          product_name: record.product_name || record['Product / Label'] || 'Packaged Food Scan',
          analysis_result: {
            verdict: record.verdict || record.Verdict,
            summary: record.summary || '',
            matches: record.matches || [],
            precautionary: record.precautionary || [],
            uncertainty_reasons: record.uncertainty_reasons || [],
            zones: record.zones || {},
          },
          ocr_stats: record.ocr_stats && Object.keys(record.ocr_stats).length
            ? record.ocr_stats
            : { avg_confidence: record.ocr_avg_conf ?? 0, full_text: record.extracted_text || '' },
          quality_stats: record.quality_stats && Object.keys(record.quality_stats).length
            ? record.quality_stats
            : { score: record.quality_score ?? 0 },
          date_stats: record.date_stats && Object.keys(record.date_stats).length
            ? record.date_stats
            : { expiry_date: record.expiry_date, status: record.expiry_status },
          evidence_image: record.evidence_image || '',
        }),
      })
      if (!resp.ok) return
      const blob = await resp.blob()
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      const cleanName = String(record.product_name || 'scan').replace(/\s+/g, '_').slice(0, 28)
      a.download = `safeeats_audit_${record.id || ''}_${cleanName}.pdf`
      a.click()
      URL.revokeObjectURL(url)
    } catch {
      // ignore
    }
  }

  const loadHistoryAndBench = async () => {
    try {
      const [hResp, bResp] = await Promise.all([fetch('/api/history'), fetch('/api/benchmark')])
      if (hResp.ok) {
        const rows = (await hResp.json()).history || []
        setHistoryRows(rows)
        if (rows.length > 0) {
          const currentExists = selectedHistoryId && rows.some((r: any) => (r.id ?? r.ID) === selectedHistoryId)
          if (!currentExists) {
            void selectHistoryRow(rows[0])
          }
        } else {
          setSelectedHistoryId(null)
          setSelectedHistoryDetail(null)
        }
      }
      if (bResp.ok) setBenchmarkData(await bResp.json())
    } catch {
      // ignore
    }
  }

  const filteredHistoryRows = useMemo(() => {
    const q = historySearch.trim().toLowerCase()
    return historyRows.filter((h) => {
      const v = String(h.verdict || h.Verdict || '')
      if (historyVerdictFilter !== 'ALL' && v !== historyVerdictFilter) return false
      if (!q) return true
      const haystack = [
        h.product_name || h['Product / Label'],
        h.source_type || h.Source,
        h.profile_name,
        v,
        h.summary,
        h.extracted_text,
        ...(h.matched_categories || []),
        ...(h.matched_terms || []),
      ]
        .filter(Boolean)
        .join(' ')
        .toLowerCase()
      return haystack.includes(q)
    })
  }, [historyRows, historySearch, historyVerdictFilter])

  const loadTaxonomy = async (q: string) => {
    try {
      const r = await fetch(`/api/taxonomy/search?q=${encodeURIComponent(q)}`)
      if (r.ok) setTaxResults((await r.json()).results || [])
    } catch {
      // ignore
    }
  }

  const verdictLabel =
    normalizedVerdict === 'READY'
      ? 'Ready to Verify'
      : normalizedVerdict === 'POTENTIAL_ALLERGEN_DETECTED'
        ? 'Potential Allergen Detected'
        : normalizedVerdict === 'CROSS_CONTAMINATION_RISK'
          ? hasProfileAdvisory
            ? 'Advisory Allergen Risk'
            : 'Facility Advisory Present'
          : normalizedVerdict === 'NO_MATCH_IN_EXTRACTED_TEXT'
            ? 'No Match in Extracted Text'
            : 'Unable to Verify'

  const verdictDotColor =
    normalizedVerdict === 'READY'
      ? 'bg-zinc-500'
      : normalizedVerdict === 'POTENTIAL_ALLERGEN_DETECTED'
        ? 'bg-[#D95B1C]'
        : normalizedVerdict === 'CROSS_CONTAMINATION_RISK'
          ? 'bg-amber-400'
          : normalizedVerdict === 'NO_MATCH_IN_EXTRACTED_TEXT'
            ? 'bg-emerald-400'
            : 'bg-amber-400'

  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0 }}
      transition={{ duration: 0.4, ease: [0.16, 1, 0.3, 1] }}
      className="relative z-10 min-h-screen bg-[#08080A] text-[#F4F4F5] flex flex-col selection:bg-[#D95B1C]/30 will-change-transform overflow-x-hidden"
    >
      <input
        ref={fileInputRef}
        type="file"
        accept="image/*,.heic,.heif"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0]
          e.target.value = ''
          if (f) {
            setTopNav('scanner')
            void runScan(f)
          }
        }}
      />
      <input
        ref={barcodeFileInputRef}
        type="file"
        accept="image/*,.heic,.heif"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0]
          e.target.value = ''
          if (f) {
            setTopNav('scanner')
            void runBarcodeImageScan(f)
          }
        }}
      />

      {/* ==================== TOP NAVBAR ==================== */}
      <header className="sticky top-0 z-30 border-b border-white/[0.07] bg-[#0B0B0E]/95 backdrop-blur-md px-3 sm:px-6 lg:px-10 h-14 flex items-center justify-between gap-2">
        {/* Left: Shield-Eye SVG + SafeEATS */}
        <button
          onClick={onBackToHero}
          className="flex items-center gap-2 sm:gap-2.5 text-left group focus:outline-none shrink-0"
          title="Return to 3D Hero"
        >
          <svg width="22" height="22" viewBox="0 0 32 32" fill="none" className="shrink-0 sm:w-6 sm:h-6">
            <path
              d="M16 3L27 7.5V15.5C27 22.2 22.3 27.6 16 29.5C9.7 27.6 5 22.2 5 15.5V7.5L16 3Z"
              stroke="#F4F4F5"
              strokeWidth="1.6"
              strokeLinejoin="round"
            />
            <path
              d="M9.5 16C11.3 13 13.5 11.5 16 11.5C18.5 11.5 20.7 13 22.5 16C20.7 19 18.5 20.5 16 20.5C13.5 20.5 11.3 19 9.5 16Z"
              stroke="#F4F4F5"
              strokeWidth="1.4"
            />
            <circle cx="16" cy="16" r="2" fill="#F4F4F5" />
          </svg>
          <span className="text-sm sm:text-[17px] tracking-[0.03em] select-none flex items-baseline">
            <span className="font-['Outfit'] font-medium text-zinc-100 group-hover:text-white transition-colors">Safe</span>
            <span className="font-['Syne'] font-extrabold bg-gradient-to-r from-emerald-300 via-teal-200 to-white bg-clip-text text-transparent">
              EATS
            </span>
          </span>
        </button>

        {/* Center: Clean Text Navigation (Scanner · History · Allergens) */}
        <nav className="flex items-center gap-3.5 sm:gap-9">
          {(['scanner', 'history', 'allergens'] as const).map((tab) => {
            const active = topNav === tab
            return (
              <button
                key={tab}
                onClick={() => {
                  setTopNav(tab)
                  if (tab === 'history') loadHistoryAndBench()
                  if (tab === 'allergens') loadTaxonomy(taxQuery)
                }}
                className={`text-[11px] sm:text-xs font-medium capitalize transition-colors ${
                  active ? 'text-white' : 'text-zinc-500 hover:text-zinc-300'
                }`}
              >
                {tab}
              </button>
            )
          })}
        </nav>

        {/* Right: Crisp White 'New Scan' Button */}
        <button
          onClick={() => {
            setTopNav('scanner')
            setScanResult(null)
            setManualText('')
            setScanError(null)
            setEditingOcr(false)
            setHoveredTerm(null)
            setHighlightedAllergenKey(null)
            fileInputRef.current?.click()
          }}
          className="px-2.5 sm:px-4 py-1.5 rounded-md bg-[#F4F4F5] text-[#09090B] text-[11px] sm:text-xs font-semibold hover:bg-white transition-colors shrink-0 whitespace-nowrap"
        >
          New Scan
        </button>
      </header>

      {/* ==================== MAIN BODY ==================== */}
      <motion.main
        initial={{ opacity: 0, y: 8 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.42, delay: 0.04, ease: [0.16, 1, 0.3, 1] }}
        className="flex-1 w-full max-w-[1460px] mx-auto px-3 sm:px-5 lg:px-10 py-3.5 sm:py-5"
      >
        {topNav === 'scanner' && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-stretch">
            {/* -------------------- LEFT COLUMN (~64% = 8/12): LABEL INSPECTOR -------------------- */}
            <section className="lg:col-span-8 bg-[#101115] border border-white/[0.08] rounded-xl p-3.5 sm:p-5 flex flex-col justify-between gap-3.5 shadow-[0_20px_50px_rgba(0,0,0,0.45)]">
              {/* Header Bar: Label Inspector + (Original | Preprocessed | OCR Overlay) */}
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2.5">
                <div className="flex items-center gap-2">
                  <h2 className="text-sm font-medium text-[#E4E4E7]">Label Inspector</h2>
                  {chemicalFormulae.length > 0 && (
                    <span
                      title="Formula-specific OCR found chemical notation. Open Extracted Text for names and safety context."
                      className="rounded-full border border-violet-400/30 bg-violet-500/[0.09] px-2 py-0.5 text-[10px] font-medium text-violet-200"
                    >
                      {chemicalFormulae.length} formula{chemicalFormulae.length === 1 ? '' : 's'} read
                    </span>
                  )}
                </div>

                <div className="w-full sm:w-auto grid grid-cols-4 sm:inline-flex p-0.5 rounded-lg bg-[#0A0B0E] border border-white/[0.08]">
                  {(
                    [
                      ['original', 'Original'],
                      ['preprocessed', 'Preprocessed'],
                      ['overlay', 'OCR Overlay'],
                      ['text', 'Extracted Text'],
                    ] as const
                  ).map(([mode, label]) => {
                    const active = inspectorTab === mode
                    return (
                      <button
                        key={mode}
                        onClick={() => setInspectorTab(mode)}
                        className={`px-1.5 sm:px-3.5 py-1.5 sm:py-1 rounded-md text-[10px] sm:text-xs font-medium transition-all text-center truncate ${
                          active
                            ? 'bg-[#23242B] text-white border border-white/[0.1] shadow-sm'
                            : 'text-zinc-500 hover:text-zinc-300 border border-transparent'
                        }`}
                      >
                        {label}
                      </button>
                    )
                  })}
                </div>
              </div>

              {/* Image Inspection Stage */}
              <div
                onDragOver={(e) => {
                  e.preventDefault()
                  setDragOver(true)
                }}
                onDragLeave={() => setDragOver(false)}
                onDrop={(e) => {
                  e.preventDefault()
                  setDragOver(false)
                  const f = e.dataTransfer.files?.[0]
                  if (f) void runScan(f)
                }}
                className={`relative rounded-lg overflow-hidden bg-[#09090C] border flex-1 min-h-[240px] sm:min-h-[340px] flex items-center justify-center p-2 transition-colors ${
                  dragOver ? 'border-[#D95B1C]' : 'border-white/[0.07]'
                }`}
              >
                {scanError && (
                  <div className="absolute top-3 left-3 right-3 z-20 rounded-md border border-red-500/40 bg-red-950/90 px-3 py-2 text-xs text-red-200 flex items-center justify-between gap-2">
                    <span className="truncate">{scanError}</span>
                    <button onClick={() => setScanError(null)} className="text-red-300 hover:text-white shrink-0">
                      <X size={13} />
                    </button>
                  </div>
                )}

                {cameraOpen ? (
                  <div className="w-full h-full flex flex-col items-center justify-center gap-3 p-4">
                    {cameraError ? (
                      <div className="text-xs text-zinc-400 text-center max-w-sm leading-relaxed">
                        {cameraError}
                      </div>
                    ) : (
                      <video
                        ref={videoRef}
                        autoPlay
                        playsInline
                        className="max-h-[340px] rounded-lg border border-white/10"
                      />
                    )}
                    <div className="flex items-center gap-2">
                      {!cameraError && (
                        <button
                          onClick={captureCameraFrame}
                          className="px-4 py-1.5 rounded-md bg-[#C84E16] text-white text-xs font-medium"
                        >
                          Capture Photo
                        </button>
                      )}
                      <button
                        onClick={() => {
                          stopCameraStream()
                          setCameraOpen(false)
                        }}
                        className="px-3 py-1.5 rounded-md bg-[#1D1E25] border border-white/10 text-zinc-300 text-xs inline-flex items-center gap-1"
                      >
                        <X size={12} /> Close
                      </button>
                    </div>
                  </div>
                ) : editingOcr ? (
                  <div className="w-full max-w-xl p-4 flex flex-col gap-3">
                    <div className="text-xs font-medium text-zinc-300">Paste or Edit Ingredients Text</div>
                    <textarea
                      value={manualText}
                      onChange={(e) => setManualText(e.target.value)}
                      placeholder="Paste product ingredients list (e.g. Enriched wheat flour, whey protein concentrate, roasted peanuts, soy lecithin)..."
                      rows={7}
                      className="w-full bg-[#121318] border border-white/15 rounded-lg p-3 text-xs font-mono-code text-zinc-100 focus:outline-none focus:border-[#D95B1C]"
                    />
                    <div className="flex justify-end gap-2">
                      <button
                        onClick={() => setEditingOcr(false)}
                        className="px-3 py-1.5 rounded-md bg-[#1C1D24] text-zinc-400 text-xs"
                      >
                        Cancel
                      </button>
                      <button
                        disabled={!manualText.trim()}
                        onClick={() => {
                          void liveReverify(selectedAllergens, manualText)
                          setEditingOcr(false)
                        }}
                        className="px-4 py-1.5 rounded-md bg-[#C84E16] disabled:opacity-40 text-white text-xs font-medium"
                      >
                        Verify Ingredients
                      </button>
                    </div>
                  </div>
                ) : inspectorTab === 'text' && scanResult?.ocr_stats?.full_text ? (
                  <div className="w-full h-full max-h-[390px] overflow-y-auto p-4 rounded-lg bg-[#0E0F14] border border-white/[0.06] flex flex-col gap-3">
                    <div className="flex items-center justify-between gap-2 text-[11px] text-zinc-400">
                      <span>
                        Pass: <span className="text-zinc-200 font-mono-code">{scanResult.ocr_stats?.selected_variant || 'OCR'}</span>
                        {` · ${scanResult.ocr_stats?.total_words || 0} tokens · ${Math.round(avgConfidence)}% conf`}
                      </span>
                      <button
                        onClick={() => setEditingOcr(true)}
                        className="text-[#E06825] hover:underline inline-flex items-center gap-1 shrink-0"
                      >
                        <Pencil size={11} /> Fix OCR Text
                      </button>
                    </div>
                    {chemicalFormulae.length > 0 && (
                      <div className="rounded-md border border-violet-400/25 bg-violet-500/[0.06] px-3 py-2.5">
                        <div className="mb-2 flex items-center justify-between gap-2 text-[10px] uppercase tracking-[0.09em] text-violet-200">
                          <span>Chemical notation detected</span>
                          <span>{chemicalFormulae.length} read</span>
                        </div>
                        <div className="flex flex-wrap gap-1.5">
                          {chemicalFormulae.slice(0, 6).map((formula: any, index: number) => (
                            <span
                              key={`${formula.formula || formula.raw_formula}-${index}`}
                              title={formula.safety_note || formula.role}
                              className="inline-flex max-w-full items-center gap-1 rounded border border-violet-300/25 bg-[#171423] px-2 py-1 text-[10px] text-violet-100"
                            >
                              <span className="font-mono-code font-semibold text-violet-200">{formula.display_formula || formula.formula}</span>
                              <span className="truncate text-violet-100/70">{formula.name}</span>
                              {formula.allergen_key ? (
                                <span className="rounded bg-[#C84E16]/80 px-1 py-px text-[8px] font-semibold uppercase text-white">Allergen alias</span>
                              ) : formula.source_ambiguous ? (
                                <span className="text-[8px] uppercase tracking-wide text-zinc-500">Source context needed</span>
                              ) : null}
                            </span>
                          ))}
                        </div>
                      </div>
                    )}
                    {scanResult.highlighted_html ? (
                      <div
                        className="text-xs leading-relaxed text-zinc-200 font-mono-code whitespace-pre-wrap [&_span]:!bg-amber-500/20 [&_span]:!text-amber-200 [&_mark]:!px-1.5 [&_mark]:!py-0.5"
                        dangerouslySetInnerHTML={{ __html: scanResult.highlighted_html }}
                      />
                    ) : (
                      <p className="text-xs leading-relaxed text-zinc-200 font-mono-code whitespace-pre-wrap">
                        {scanResult.ocr_stats.full_text}
                      </p>
                    )}
                  </div>
                ) : activeImageSrc ? (
                  <div className="relative inline-block max-w-full">
                    <img
                      src={activeImageSrc}
                      alt={scanResult?.product_name || 'Food label'}
                      className="block max-h-[390px] w-auto max-w-full rounded select-none"
                    />

                    {/* Clean Color-Coded SVG Overlays aligned to Tesseract boxes */}
                    {inspectorTab === 'overlay' && scanResult?.image_width && scanResult?.image_height && (
                      <svg
                        viewBox={`0 0 ${scanResult.image_width} ${scanResult.image_height}`}
                        className="absolute inset-0 w-full h-full"
                        preserveAspectRatio="xMidYMid meet"
                      >
                        {mergedSvgBoxes
                          .filter((mb) => mb.kind !== 'uncertain' || normalizedVerdict === 'UNABLE_TO_VERIFY')
                          .map((mb, i) => {
                          const hLower = hoveredTerm?.toLowerCase() || ''
                          const hParts = hLower.split(/\s+/).filter(Boolean)
                          const isHovered =
                            hoveredTerm !== null &&
                            mb.words.some((w) =>
                              hParts.some((p) => p === w || (p.length >= 4 && w.includes(p)) || (w.length >= 4 && p.includes(w)))
                            )

                          const strokeColor =
                            mb.kind === 'allergen'
                              ? i % 2 === 0
                                ? '#A62B2B'
                                : '#C45B20'
                              : mb.kind === 'formula'
                                ? '#8B5CF6'
                                : mb.kind === 'uncertain' || mb.kind === 'precautionary'
                                ? '#D97706'
                                : '#0284C7'
                          const overlayMatch = mb.kind === 'allergen' ? getOverlayMatch(mb.words) : null
                          const overlayPrecautionary = mb.kind === 'precautionary' ? getOverlayPrecautionary(mb.words) : null
                          const interactiveEvidence = overlayMatch || overlayPrecautionary
                          const isSelected =
                            overlayMatch?.category_key === highlightedAllergenKey ||
                            overlayPrecautionary?.categoryKey === highlightedAllergenKey

                          return (
                            <rect
                              key={mb.id}
                              x={mb.x - 3}
                              y={mb.y - 3}
                              width={mb.width + 6}
                              height={mb.height + 6}
                              rx={5}
                              fill={strokeColor}
                              fillOpacity={isSelected || isHovered ? 0.27 : 0.05}
                              stroke={isSelected ? '#F59E0B' : strokeColor}
                              strokeWidth={isSelected || isHovered ? 3.4 : 2.1}
                              strokeDasharray={mb.kind === 'uncertain' ? '5 3' : mb.kind === 'formula' ? '3 2' : undefined}
                              role={interactiveEvidence ? 'button' : undefined}
                              tabIndex={interactiveEvidence ? 0 : undefined}
                              aria-label={
                                overlayMatch
                                  ? `Highlight ${shortCategoryName(overlayMatch.category_name, overlayMatch.category_key)} evidence`
                                  : overlayPrecautionary?.categoryKey
                                    ? `Highlight ${CATEGORY_LABEL_MAP[overlayPrecautionary.categoryKey]} advisory`
                                    : undefined
                              }
                              className={interactiveEvidence ? 'cursor-pointer' : undefined}
                              onPointerDown={() => {
                                if (overlayMatch) focusAllergen(overlayMatch)
                                else focusPrecautionaryEvidence(overlayPrecautionary)
                              }}
                              onMouseEnter={() => {
                                if (overlayMatch) focusAllergen(overlayMatch)
                                else focusPrecautionaryEvidence(overlayPrecautionary)
                              }}
                              onMouseLeave={() => interactiveEvidence && clearAllergenFocus()}
                              onFocus={() => {
                                if (overlayMatch) focusAllergen(overlayMatch)
                                else focusPrecautionaryEvidence(overlayPrecautionary)
                              }}
                              onBlur={() => interactiveEvidence && clearAllergenFocus()}
                              onKeyDown={(event) => {
                                if (interactiveEvidence && (event.key === 'Enter' || event.key === ' ')) {
                                  event.preventDefault()
                                  if (overlayMatch) focusAllergen(overlayMatch)
                                  else focusPrecautionaryEvidence(overlayPrecautionary)
                                }
                              }}
                            />
                          )
                        })}
                      </svg>
                    )}

                    {scanning && (
                      <div className="absolute inset-0 bg-[#08080A]/75 backdrop-blur-sm flex items-center justify-center rounded">
                        <div className="text-xs font-mono-code tracking-wider text-zinc-200 uppercase">
                          Scanning OpenCV + Tesseract...
                        </div>
                      </div>
                    )}
                  </div>
                ) : scanResult?.ocr_stats?.full_text ? (
                  <div className="w-full max-w-xl p-5 rounded-lg border border-white/[0.08] bg-[#101116] flex flex-col gap-3">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-medium text-zinc-300">Direct Ingredient Text Verification</span>
                      <button
                        onClick={() => setEditingOcr(true)}
                        className="text-[#E06825] hover:underline inline-flex items-center gap-1"
                      >
                        <Pencil size={11} /> Modify Text
                      </button>
                    </div>
                    <p className="text-xs font-mono-code text-zinc-200 leading-relaxed whitespace-pre-wrap max-h-56 overflow-y-auto">
                      {scanResult.ocr_stats.full_text}
                    </p>
                  </div>
                ) : (
                  <div className="w-full h-full flex flex-col items-center justify-center text-center px-6 py-10 gap-3.5">
                    {scanning ? (
                      <div className="text-xs font-mono-code tracking-wider text-zinc-200 uppercase">
                        Scanning OpenCV + Tesseract...
                      </div>
                    ) : (
                      <>
                        <button
                          type="button"
                          onClick={() => fileInputRef.current?.click()}
                          aria-label="Select a product label image"
                          title="Select a product label image"
                          className="w-14 h-14 rounded-full bg-[#15161D] border border-white/10 flex items-center justify-center text-zinc-300 hover:bg-[#20212A] hover:border-white/25 hover:text-white focus:outline-none focus-visible:ring-2 focus-visible:ring-[#D95B1C] transition-colors"
                        >
                          <Upload size={21} aria-hidden="true" />
                        </button>
                        <div className="space-y-1">
                          <div className="text-sm font-medium text-zinc-200">
                            Drop a label image or select a file
                          </div>
                          <p className="text-xs text-zinc-500 max-w-md">
                            Supports PNG, JPG, WEBP, and iPhone HEIC photos · Press <span className="text-zinc-300 font-mono-code">⌘V / Ctrl+V</span> to paste a screenshot · Or paste ingredient text directly
                          </p>
                        </div>
                        <div className="flex flex-wrap items-center justify-center gap-2 pt-1">
                          <button
                            onClick={() => fileInputRef.current?.click()}
                            className="px-3.5 py-1.5 rounded-md bg-[#F4F4F5] text-[#09090B] text-xs font-semibold hover:bg-white transition-colors"
                          >
                            Select Image
                          </button>
                          <button
                            onClick={() => setEditingOcr(true)}
                            className="px-3.5 py-1.5 rounded-md bg-[#191A21] border border-white/10 text-zinc-200 text-xs hover:border-white/25 transition-colors inline-flex items-center gap-1.5"
                          >
                            <ClipboardPaste size={12} /> Paste Ingredients
                          </button>
                          <button
                            onClick={() => barcodeFileInputRef.current?.click()}
                            className="px-3.5 py-1.5 rounded-md bg-amber-400/[0.08] border border-amber-300/25 text-amber-100 text-xs hover:bg-amber-400/[0.14] hover:border-amber-200/45 transition-colors inline-flex items-center gap-1.5"
                          >
                            <Barcode size={13} /> Scan Barcode
                          </button>
                        </div>
                      </>
                    )}
                  </div>
                )}
              </div>

              {/* Clean Utility & Scan Status Bar */}
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 px-0.5 text-[11px] text-zinc-500">
                <div className="flex items-center gap-2 truncate max-w-full sm:max-w-[65%]">
                  {scanResult ? (
                    <span className="truncate text-zinc-400">
                      <span className="text-zinc-200 font-medium">{scanResult.product_name}</span>
                      {` · ${scanResult.ocr_stats?.total_words || 0} words`}
                      {scanResult.quality_stats?.status ? ` · ${scanResult.quality_stats.status}` : ''}
                    </span>
                  ) : (
                    <span>Drag &amp; drop image · ⌘V / Ctrl+V paste · Live OCR &amp; 33 worldwide standards</span>
                  )}
                </div>
                <div className="flex items-center gap-3 shrink-0">
                  <button
                    onClick={() => setEditingOcr((v) => !v)}
                    className="inline-flex items-center gap-1 hover:text-zinc-200 transition-colors"
                  >
                    <Pencil size={11} /> {scanResult ? 'Edit Text' : 'Type / Paste Text'}
                  </button>
                  {scanResult && (
                    <button
                      onClick={resetScan}
                      className="inline-flex items-center gap-1 hover:text-zinc-200 transition-colors"
                    >
                      <RotateCcw size={11} /> Clear
                    </button>
                  )}
                  <button
                    disabled={!scanResult}
                    onClick={handleDownloadPdf}
                    className="inline-flex items-center gap-1 hover:text-zinc-200 disabled:opacity-35 disabled:pointer-events-none transition-colors"
                  >
                    <FileDown size={11} /> PDF Report
                  </button>
                </div>
              </div>

              {/* Capture and barcode actions */}
              <div className="grid grid-cols-2 gap-3 pt-0.5">
                <button
                  onClick={() => fileInputRef.current?.click()}
                  onDragOver={(e) => {
                    e.preventDefault()
                    setDragOver(true)
                  }}
                  onDragLeave={() => setDragOver(false)}
                  onDrop={(e) => {
                    e.preventDefault()
                    setDragOver(false)
                    const f = e.dataTransfer.files?.[0]
                    if (f) void runScan(f)
                  }}
                  className="flex items-center justify-center gap-2 py-2.5 px-4 rounded-lg border border-dashed border-white/[0.15] hover:border-white/30 bg-[#0D0E12] hover:bg-[#13141A] text-xs font-medium text-zinc-300 transition-colors"
                >
                  <Upload size={14} className="text-zinc-400" />
                  <span>Upload Label</span>
                </button>

                <button
                  onClick={openCamera}
                  className="flex items-center justify-center gap-2 py-2.5 px-4 rounded-lg border border-white/[0.08] bg-[#1C1D24] hover:bg-[#242630] text-xs font-medium text-zinc-200 transition-colors"
                >
                  <Camera size={14} className="text-[#D95B1C]" />
                  <span>Use Camera</span>
                </button>
              </div>
              <div className="rounded-lg border border-amber-300/15 bg-amber-400/[0.035] px-3 py-2.5 flex flex-col sm:flex-row sm:items-center gap-2">
                <div className="flex items-center gap-2 shrink-0 text-xs text-amber-100">
                  <Barcode size={15} className="text-amber-300" />
                  <span className="font-medium">Barcode lookup</span>
                </div>
                <input
                  value={barcodeValue}
                  onChange={(e) => setBarcodeValue(e.target.value.replace(/[^0-9]/g, ''))}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') void lookupBarcode()
                  }}
                  inputMode="numeric"
                  maxLength={14}
                  placeholder="EAN-13 / UPC-A"
                  aria-label="Product barcode number"
                  className="min-w-0 flex-1 h-8 rounded-md border border-white/[0.10] bg-[#090A0D] px-2.5 font-mono-code text-xs text-zinc-100 placeholder:text-zinc-600 outline-none focus:border-amber-300/60"
                />
                <div className="grid grid-cols-2 gap-2 shrink-0">
                  <button
                    type="button"
                    onClick={() => barcodeFileInputRef.current?.click()}
                    disabled={barcodeBusy}
                    className="h-8 px-3 rounded-md border border-white/[0.10] text-xs text-zinc-200 hover:border-white/25 hover:bg-white/[0.04] disabled:opacity-50 transition-colors"
                  >
                    Photo
                  </button>
                  <button
                    type="button"
                    onClick={() => void lookupBarcode()}
                    disabled={barcodeBusy}
                    className="h-8 px-3 rounded-md bg-amber-400 text-xs font-semibold text-[#221405] hover:bg-amber-300 disabled:opacity-50 transition-colors"
                  >
                    {barcodeBusy ? 'Reading…' : 'Lookup'}
                  </button>
                </div>
              </div>
            </section>

            {/* -------------------- RIGHT COLUMN (~36% = 4/12): 3 STACKED CARDS -------------------- */}
            <section className="lg:col-span-4 flex flex-col gap-3.5">
              {/* Card 1: Verdict Header + Inline Confidence Bar + 3 State Tabs */}
              <div className="bg-[#101115] border border-white/[0.08] rounded-xl p-4 flex flex-col gap-3.5 shadow-[0_20px_50px_rgba(0,0,0,0.45)]">
                <div className="flex items-center gap-2.5">
                  <span className={`w-2.5 h-2.5 rounded-full shrink-0 ${verdictDotColor}`} />
                  <h2 className="text-[15px] font-medium text-white tracking-tight">{verdictLabel}</h2>
                </div>

                {/* Inline Confidence Text + Thin Horizontal Progress Bar */}
                <div className="flex items-center gap-3">
                  <span className="text-xs text-zinc-400 whitespace-nowrap tabular-nums">
                    {scanResult
                      ? scanResult?.ocr_stats?.selected_variant === 'barcode_catalog'
                        ? scanResult?.ocr_stats?.confidence_label || 'Barcode Catalog'
                        : `${Math.round(avgConfidence)}% ${activeImageSrc ? scanResult?.ocr_stats?.confidence_label || 'OCR confidence' : 'Text Verified'}`
                      : 'Awaiting scan'}
                  </span>
                  <div className="flex-1 h-1 rounded-full bg-white/[0.1] overflow-hidden">
                    <motion.div
                      initial={{ width: 0 }}
                      animate={{ width: `${scanResult ? Math.min(100, Math.max(4, avgConfidence)) : 0}%` }}
                      transition={{ duration: 0.55, ease: [0.22, 1, 0.36, 1] }}
                      className={`h-full rounded-full ${
                        isLowConf
                          ? 'bg-amber-400'
                          : normalizedVerdict === 'NO_MATCH_IN_EXTRACTED_TEXT'
                            ? 'bg-emerald-400'
                            : 'bg-[#D4D4D8]'
                      }`}
                    />
                  </div>
                </div>

                {/* 3 State Selector Track */}
                <div className="grid grid-cols-3 p-1 rounded-lg bg-[#0A0B0E] border border-white/[0.06] gap-1">
                  {(
                    [
                      [
                        'POTENTIAL_ALLERGEN_DETECTED',
                        normalizedVerdict === 'CROSS_CONTAMINATION_RISK' && hasProfileAdvisory ? 'Advisory' : 'Detected',
                        normalizedVerdict === 'CROSS_CONTAMINATION_RISK' && hasProfileAdvisory
                          ? 'bg-amber-600 text-white font-medium shadow-sm'
                          : 'bg-[#C84E16] text-white font-medium shadow-sm',
                      ],
                      ['NO_MATCH_IN_EXTRACTED_TEXT', 'No Match', 'bg-emerald-600 text-white font-medium shadow-sm'],
                      ['UNABLE_TO_VERIFY', 'Unable to Verify', 'bg-amber-600 text-white font-medium shadow-sm'],
                    ] as const
                  ).map(([key, label, activeCls]) => {
                    const active =
                      normalizedVerdict === key ||
                      (key === 'POTENTIAL_ALLERGEN_DETECTED' &&
                        normalizedVerdict === 'CROSS_CONTAMINATION_RISK' &&
                        hasProfileAdvisory) ||
                      (key === 'NO_MATCH_IN_EXTRACTED_TEXT' &&
                        normalizedVerdict === 'CROSS_CONTAMINATION_RISK' &&
                        !hasProfileAdvisory)
                    return (
                      <div
                        key={key}
                        className={`text-center py-1.5 px-1.5 rounded-md text-[11px] whitespace-nowrap transition-all ${
                          active ? activeCls : 'text-zinc-500'
                        }`}
                      >
                        {label}
                      </div>
                    )
                  })}
                </div>
              </div>

              {/* Card 2: Matched Evidence */}
              <div className="bg-[#101115] border border-white/[0.08] rounded-xl p-4 flex flex-col gap-2.5 shadow-[0_20px_50px_rgba(0,0,0,0.45)]">
                <div className="flex items-center justify-between">
                  <h3 className="text-sm font-medium text-[#E4E4E7]">Matched Evidence</h3>
                  <div className="flex items-center gap-2">
                    {scanResult?.matches?.length ? (
                      <span className="text-[10px] font-mono-code text-[#E06825]">
                        {scanResult.matches.length} found
                      </span>
                    ) : null}
                    {scanResult?.date_stats?.expiry_date && (
                      <span className="text-[10px] font-mono-code text-sky-400">
                        EXP {scanResult.date_stats.expiry_date}
                      </span>
                    )}
                  </div>
                </div>

                <div className="divide-y divide-white/[0.05] max-h-[210px] overflow-y-auto overflow-x-hidden pr-1">
                  {scanResult?.matches?.length || scanResult?.contradictions?.length || scanResult?.precautionary?.length ? (
                    <>
                      {(scanResult.contradictions || []).map((c: any, idx: number) => (
                        <div key={`c-${idx}`} className="py-2 px-1.5 flex items-center justify-between gap-2 text-xs">
                          <span className="text-red-200 truncate">
                            Claim &ldquo;{c.claim}&rdquo; contradicted by {c.matched_term}
                          </span>
                          <span className="shrink-0 px-2 py-0.5 rounded-full text-[10px] font-medium bg-red-900/60 text-red-200">
                            Contradiction
                          </span>
                        </div>
                      ))}

                      {(scanResult.matches || []).map((m: MatchRule, idx: number) => {
                        const rawTerm = m.matched_term.split('≈')[0].trim()
                        const catShort = shortCategoryName(m.category_name, m.category_key)
                        const isExact =
                          m.match_type.toLowerCase().includes('exact') && !m.match_type.toLowerCase().includes('synonym')
                        const isFormulaAlias = m.match_type.toLowerCase().includes('chemical formula')
                        const isActive = highlightedAllergenKey === m.category_key || hoveredTerm === rawTerm
                        const badgeCls = isFormulaAlias
                          ? 'bg-violet-500/20 text-violet-200 border border-violet-400/25'
                          : isExact
                            ? 'bg-[#632224] text-[#F7B9BA]'
                            : 'bg-[#592E14] text-[#F5C5A3]'

                        return (
                          <div
                            key={`m-${idx}`}
                            onClick={() => focusAllergen(m)}
                            onMouseEnter={() => focusAllergen(m)}
                            onMouseLeave={clearAllergenFocus}
                            className={`relative py-2.5 pl-3 pr-1.5 rounded flex items-center justify-between gap-2 cursor-pointer transition-colors ${
                              isActive
                                ? 'bg-[#E06825]/[0.08] before:absolute before:left-0 before:top-2 before:bottom-2 before:w-0.5 before:rounded-full before:bg-[#E06825]'
                                : 'hover:bg-white/[0.02]'
                            }`}
                          >
                            <span className={`text-[13px] truncate ${isActive ? 'text-zinc-50' : 'text-zinc-200'}`}>
                              {isFormulaAlias ? rawTerm : toTitleCase(rawTerm)}
                            </span>
                            <span className={`shrink-0 px-2.5 py-0.5 rounded-full text-[11px] font-medium ${badgeCls} ${isActive ? 'ring-1 ring-white/10' : ''}`}>
                              {catShort} · {isFormulaAlias ? 'Formula' : m.match_type.includes('Fuzzy') ? 'Fuzzy' : isExact ? 'Exact' : 'Synonym'}
                            </span>
                          </div>
                        )
                      })}

                      {(scanResult.precautionary || []).map((p: any, idx: number) => {
                        const cats: string[] = Array.isArray(p.affected_categories) ? p.affected_categories : []
                        const catLabel = cats.length
                          ? cats.map((c: string) => c.split('/')[0].trim()).join(', ')
                          : p.category_name
                            ? shortCategoryName(p.category_name, p.category_key || '')
                            : 'Facility'
                        const primaryTerm = Array.isArray(p.matched_terms) && p.matched_terms[0] ? p.matched_terms[0] : null
                        const resolvedPrecKey = resolveProfileKey(
                          cats,
                          Array.isArray(p.affected_category_keys) ? p.affected_category_keys[0] : p.category_key
                        )
                        const focusPrecautionary = () => {
                          if (primaryTerm) setHoveredTerm(primaryTerm)
                          if (resolvedPrecKey) setHighlightedAllergenKey(resolvedPrecKey)
                        }
                        const isPrecActive = Boolean(
                          (resolvedPrecKey && highlightedAllergenKey === resolvedPrecKey) ||
                            (primaryTerm && hoveredTerm === primaryTerm)
                        )
                        return (
                          <div
                            key={`p-${idx}`}
                            onClick={focusPrecautionary}
                            onMouseEnter={focusPrecautionary}
                            onMouseLeave={clearAllergenFocus}
                            className={`py-2 px-1.5 rounded flex items-center justify-between gap-2 text-xs cursor-pointer transition-colors ${
                              isPrecActive
                                ? 'bg-amber-500/20 ring-1 ring-amber-400/40'
                                : p.affects_profile
                                  ? 'bg-amber-500/[0.06] hover:bg-amber-500/10'
                                  : 'hover:bg-white/[0.03]'
                            }`}
                          >
                            <span className="text-amber-200/90 truncate">{p.phrase || p.category_name}</span>
                            <span
                              className={`shrink-0 px-2 py-0.5 rounded-full text-[10px] font-medium ${
                                p.affects_profile
                                  ? 'bg-amber-600/35 text-amber-200 border border-amber-500/40'
                                  : 'bg-amber-900/50 text-amber-300'
                              }`}
                            >
                              {catLabel} · Advisory
                            </span>
                          </div>
                        )
                      })}
                    </>
                  ) : (
                    <div className="py-4 text-xs text-zinc-500">
                      {normalizedVerdict === 'READY'
                        ? 'Select your allergens below, then scan a product label or paste ingredients.'
                        : normalizedVerdict === 'UNABLE_TO_VERIFY'
                          ? scanResult?.uncertainty_reasons?.[0] ||
                            'Low OCR confidence (<60%). Please inspect the physical label directly.'
                          : 'No allergen evidence matched for active profile.'}
                    </div>
                  )}
                </div>
              </div>

              {/* Card 3: Allergen Profile */}
              <div className="bg-[#101115] border border-white/[0.08] rounded-xl p-3.5 sm:p-4 flex-1 flex flex-col justify-between gap-3.5 shadow-[0_20px_50px_rgba(0,0,0,0.45)]">
                <div>
                  <div className="flex items-start justify-between gap-2 mb-1.5 relative">
                    <div>
                      <h3 className="text-sm font-medium text-[#E4E4E7]">Allergen Profile</h3>
                      <p className="mt-1 text-[11px] leading-4 text-zinc-500">Select allergens to screen for on every scan.</p>
                    </div>

                    <button
                      onClick={() => setProfileMenuOpen((v) => !v)}
                      aria-haspopup="listbox"
                      aria-expanded={profileMenuOpen}
                      className="inline-flex max-w-[145px] shrink-0 items-center gap-1.5 px-2.5 py-1.5 rounded-md bg-[#181920] border border-white/[0.10] text-[11px] font-medium text-zinc-200 hover:border-white/25 hover:bg-[#202128] transition-colors"
                    >
                      <span className="truncate">{activeProfileName}</span>
                      <ChevronDown size={12} className="text-zinc-400 shrink-0" />
                    </button>

                    {profileMenuOpen && (
                      <div role="listbox" aria-label="Saved allergen profiles" className="absolute right-0 top-9 z-20 w-56 max-h-60 overflow-y-auto rounded-lg bg-[#16171D] border border-white/15 shadow-xl py-1">
                        {profiles.map((p) => (
                          <button
                            key={p.name}
                            onClick={() => applyAllergenSelection(p.allergens, p.name, p.custom_keywords)}
                            role="option"
                            aria-selected={p.name === activeProfileName}
                            className={`w-full text-left px-3 py-2 text-xs flex items-center justify-between gap-2 ${
                              p.name === activeProfileName ? 'bg-white/[0.06] text-white' : 'text-zinc-200 hover:bg-white/[0.06]'
                            }`}
                          >
                            <span className="truncate">{p.name}</span>
                            <span className="text-[10px] text-zinc-500 shrink-0">{p.allergens.length} selected</span>
                          </button>
                        ))}
                      </div>
                    )}
                  </div>

                  {/* Worldwide Allergen Pill Grid (33 Standards) */}
                  <div className="mb-2.5 flex items-center justify-between text-[10px] uppercase tracking-[0.08em] text-zinc-500">
                    <span>Monitored allergens</span>
                    <span>{selectedAllergens.length} of {ALL_ALLERGENS.length}</span>
                  </div>
                  <div
                    ref={profileGridRef}
                    className="grid grid-cols-3 gap-2 max-h-[126px] overflow-y-auto overflow-x-hidden pr-1 scroll-smooth"
                    aria-label="Active allergen profile"
                  >
                    {ALL_ALLERGENS.map((pill) => {
                      const active = selectedAllergens.includes(pill.key)
                      const isHighlighted = highlightedAllergenKey === pill.key
                      return (
                        <button
                          key={pill.key}
                          ref={(element) => {
                            profilePillRefs.current[pill.key] = element
                          }}
                          onClick={() => toggleAllergen(pill.key)}
                          aria-current={isHighlighted ? 'true' : undefined}
                          className={`min-w-0 flex items-center justify-between px-2.5 py-1.5 rounded-full text-xs font-medium border transition-all ${
                            isHighlighted
                              ? 'border-[#FCD34D] bg-[#F59E0B] text-[#1C1206] shadow-[0_5px_16px_rgba(245,158,11,0.26)]'
                              : active
                              ? 'border-[#A94918] bg-[#19120D] text-[#F4F4F5]'
                              : 'border-white/[0.06] bg-[#1C1D24] text-zinc-500 hover:text-zinc-300'
                          }`}
                        >
                          <span className="inline-flex items-center gap-1.5 min-w-0 truncate">
                            <span
                              className={`w-3 h-3 rounded-full border shrink-0 flex items-center justify-center ${
                                isHighlighted
                                  ? 'border-[#1C1206] bg-[#1C1206] text-[#FCD34D]'
                                  : active
                                  ? 'border-[#C84E16]'
                                  : 'border-zinc-600 bg-zinc-600/30'
                              }`}
                            >
                              {isHighlighted && <Check size={8} strokeWidth={3.5} />}
                            </span>
                            <span className="truncate">{pill.label}</span>
                          </span>
                          {isHighlighted ? (
                            <Check size={14} strokeWidth={3} className="shrink-0 ml-1" aria-label="OCR selection" />
                          ) : (
                            active && <span className="w-1.5 h-1.5 rounded-full bg-[#D95B1C] shrink-0 ml-1" />
                          )}
                        </button>
                      )
                    })}
                    {customKeywords.map((keyword) => {
                      const isHighlighted = highlightedAllergenKey === 'custom' && hoveredTerm?.toLowerCase() === keyword.toLowerCase()
                      return (
                        <button
                          key={`custom-${keyword}`}
                          ref={(element) => {
                            profilePillRefs.current.custom = element
                          }}
                          onClick={() => removeCustomKeyword(keyword)}
                          title="Personal watch term — click to remove"
                          aria-current={isHighlighted ? 'true' : undefined}
                          className={`min-w-0 flex items-center justify-between px-2.5 py-1.5 rounded-full text-xs font-medium border transition-all ${
                            isHighlighted
                              ? 'border-[#FCD34D] bg-[#F59E0B] text-[#1C1206] shadow-[0_5px_16px_rgba(245,158,11,0.26)]'
                              : 'border-violet-400/40 bg-violet-500/[0.11] text-violet-100 hover:bg-violet-500/[0.18]'
                          }`}
                        >
                          <span className="truncate">{keyword}</span>
                          <X size={12} className="shrink-0 ml-1.5" aria-label={`Remove ${keyword}`} />
                        </button>
                      )
                    })}
                  </div>
                </div>

                {/* New Profile Input or Footer Bar */}
                {creatingProfile ? (
                  <div className="pt-3 border-t border-white/[0.07] flex items-center gap-2">
                    <input
                      value={newProfileName}
                      onChange={(e) => setNewProfileName(e.target.value)}
                      placeholder="Profile name..."
                      className="flex-1 bg-[#0A0B0E] border border-white/15 rounded-md px-2.5 py-1 text-xs text-white focus:outline-none focus:border-[#C84E16]"
                    />
                    <button
                      onClick={() => {
                        if (newProfileName.trim()) {
                          saveCurrentProfile(newProfileName.trim())
                          setNewProfileName('')
                        }
                        setCreatingProfile(false)
                      }}
                      className="px-2.5 py-1 rounded-md bg-[#C84E16] text-white text-xs font-medium"
                    >
                      Save
                    </button>
                    <button
                      onClick={() => setCreatingProfile(false)}
                      className="text-xs text-zinc-500 hover:text-zinc-300"
                    >
                      Cancel
                    </button>
                  </div>
                ) : (
                  <div className="pt-3 border-t border-white/[0.07] flex items-center justify-between text-xs text-zinc-500">
                    <span>{profileStatus}</span>
                    <div className="flex items-center gap-4 text-zinc-400">
                      <button
                        onClick={() => setCreatingProfile(true)}
                        className="inline-flex items-center gap-1 hover:text-white transition-colors"
                      >
                        <Plus size={12} /> New
                      </button>
                      <button
                        onClick={() => saveCurrentProfile()}
                        className="hover:text-white transition-colors font-medium"
                      >
                        Save Profile
                      </button>
                    </div>
                  </div>
                )}
              </div>
            </section>
          </div>
        )}

        {/* ==================== HISTORY TAB ==================== */}
        {topNav === 'history' && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
            <div className="lg:col-span-8 bg-[#101115] border border-white/[0.08] rounded-xl p-3.5 sm:p-5 flex flex-col">
              <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                <div className="flex items-center gap-2.5">
                  <h3 className="text-sm font-medium text-[#E4E4E7]">SQLite Scan Audit History</h3>
                  <span className="px-2 py-0.5 rounded-full bg-white/[0.05] border border-white/[0.08] font-mono-code text-[10px] text-zinc-400">
                    {filteredHistoryRows.length}
                    {filteredHistoryRows.length !== historyRows.length ? ` / ${historyRows.length}` : ''} logs
                  </span>
                </div>
                <div className="flex items-center gap-2">
                  <a
                    href="/api/history/export?format=csv"
                    className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md border border-white/10 bg-[#181920] text-zinc-300 hover:text-white text-[11px] transition-colors"
                  >
                    <Download size={11} /> CSV
                  </a>
                  <a
                    href="/api/history/export?format=json"
                    className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md border border-white/10 bg-[#181920] text-zinc-300 hover:text-white text-[11px] transition-colors"
                  >
                    <Download size={11} /> JSON
                  </a>
                  <button
                    onClick={async () => {
                      await fetch('/api/history', { method: 'DELETE' })
                      setHistoryRows([])
                      setSelectedHistoryId(null)
                      setSelectedHistoryDetail(null)
                    }}
                    className="inline-flex items-center gap-1.5 px-3 py-1 rounded-md border border-red-500/30 bg-red-500/10 text-red-300 text-xs hover:bg-red-500/20 transition-colors"
                  >
                    <Trash2 size={12} /> Clear Log
                  </button>
                </div>
              </div>

              <div className="flex flex-col sm:flex-row gap-2 mb-3">
                <div className="relative flex-1">
                  <Search size={13} className="absolute left-2.5 top-1/2 -translate-y-1/2 text-zinc-500" />
                  <input
                    value={historySearch}
                    onChange={(e) => setHistorySearch(e.target.value)}
                    placeholder="Filter by product, ingredient text, allergen, or profile..."
                    className="w-full bg-[#09090C] border border-white/10 rounded-md pl-8 pr-3 py-1.5 text-xs text-white placeholder:text-zinc-600 focus:outline-none focus:border-[#D95B1C]"
                  />
                </div>
                <select
                  value={historyVerdictFilter}
                  onChange={(e) => setHistoryVerdictFilter(e.target.value)}
                  className="bg-[#09090C] border border-white/10 rounded-md px-2.5 py-1.5 text-xs text-zinc-300 focus:outline-none focus:border-[#D95B1C]"
                >
                  <option value="ALL">All Verdicts</option>
                  <option value="POTENTIAL_ALLERGEN_DETECTED">Potential Allergen</option>
                  <option value="CROSS_CONTAMINATION_RISK">Cross-Contamination</option>
                  <option value="NO_MATCH_IN_EXTRACTED_TEXT">No Match</option>
                  <option value="UNABLE_TO_VERIFY">Unable to Verify</option>
                </select>
              </div>

              <div className="max-h-[420px] overflow-y-auto">
                {filteredHistoryRows.length ? (
                  <>
                    {/* Mobile Card List (< md) */}
                    <div className="md:hidden space-y-2.5">
                      {filteredHistoryRows.map((h) => {
                        const rowId = h.id ?? h.ID
                        const isSelected = selectedHistoryId === rowId
                        const verdict = String(h.verdict || h.Verdict || '')
                        const verdictColor =
                          verdict === 'POTENTIAL_ALLERGEN_DETECTED'
                            ? 'text-[#E06825] bg-[#D95B1C]/15 border-[#D95B1C]/30'
                            : verdict === 'CROSS_CONTAMINATION_RISK' || verdict === 'UNABLE_TO_VERIFY'
                              ? 'text-amber-300 bg-amber-500/10 border-amber-500/30'
                              : 'text-emerald-300 bg-emerald-500/10 border-emerald-500/30'
                        const terms: string[] = h.matched_terms || []
                        const ocrVal = h.ocr_avg_conf ?? h['OCR Conf (%)']
                        return (
                          <div
                            key={`m-${rowId}`}
                            onClick={() => void selectHistoryRow(h)}
                            className={`rounded-lg border p-3 space-y-2 cursor-pointer transition-colors ${
                              isSelected
                                ? 'bg-[#171922] border-[#D95B1C]/50'
                                : 'bg-[#0B0B0E] border-white/[0.07]'
                            }`}
                          >
                            <div className="flex items-start justify-between gap-2">
                              <div className="min-w-0">
                                <div className="font-medium text-xs text-zinc-100 truncate">
                                  {h.product_name || h['Product / Label']}
                                </div>
                                <div className="flex flex-wrap items-center gap-1.5 mt-1 text-[10px] text-zinc-500 font-mono-code">
                                  <span>#{rowId}</span>
                                  <span>{h.scanned_at || h.Timestamp}</span>
                                  <span className="px-1.5 py-0.5 rounded bg-white/[0.05] text-zinc-400 font-sans">
                                    {h.source_type || h.Source}
                                  </span>
                                </div>
                              </div>
                              <button
                                type="button"
                                onClick={(e) => void handleDeleteHistoryRow(e, rowId)}
                                title="Delete scan entry"
                                className="p-1 rounded text-zinc-500 hover:text-red-400 shrink-0"
                              >
                                <Trash2 size={13} />
                              </button>
                            </div>
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <span className={`inline-block px-2 py-0.5 rounded border font-mono-code text-[10px] ${verdictColor}`}>
                                {verdict}
                              </span>
                              <span className="font-mono-code text-[11px] text-zinc-400">
                                {ocrVal !== null && ocrVal !== undefined && ocrVal !== '-' ? `${ocrVal}% OCR` : '-'}
                              </span>
                            </div>
                            {terms.length > 0 && (
                              <div className="flex flex-wrap gap-1">
                                {terms.slice(0, 4).map((t: string, idx: number) => (
                                  <span
                                    key={`m-${rowId}-${t}-${idx}`}
                                    className="px-1.5 py-0.5 rounded bg-[#D95B1C]/15 border border-[#D95B1C]/25 text-[10px] text-[#FDBA74] font-mono-code"
                                  >
                                    {t}
                                  </span>
                                ))}
                                {terms.length > 4 && (
                                  <span className="text-[10px] text-zinc-500 font-mono-code">+{terms.length - 4}</span>
                                )}
                              </div>
                            )}
                          </div>
                        )
                      })}
                    </div>

                    {/* Desktop Table (>= md) */}
                    <div className="hidden md:block overflow-x-auto">
                      <table className="w-full text-left text-xs">
                        <thead className="text-zinc-500 border-b border-white/[0.08] sticky top-0 bg-[#101115] z-10">
                          <tr>
                            <th className="py-2 pr-3 font-medium">Time</th>
                            <th className="py-2 pr-3 font-medium">Product &amp; Source</th>
                            <th className="py-2 pr-3 font-medium">Verdict</th>
                            <th className="py-2 pr-3 font-medium">Detected</th>
                            <th className="py-2 pr-2 font-medium text-right">OCR / Qual</th>
                            <th className="py-2 pl-2 font-medium text-right">Actions</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-white/[0.05]">
                          {filteredHistoryRows.map((h) => {
                            const rowId = h.id ?? h.ID
                            const isSelected = selectedHistoryId === rowId
                            const verdict = String(h.verdict || h.Verdict || '')
                            const verdictColor =
                              verdict === 'POTENTIAL_ALLERGEN_DETECTED'
                                ? 'text-[#E06825] bg-[#D95B1C]/15 border-[#D95B1C]/30'
                                : verdict === 'CROSS_CONTAMINATION_RISK' || verdict === 'UNABLE_TO_VERIFY'
                                  ? 'text-amber-300 bg-amber-500/10 border-amber-500/30'
                                  : 'text-emerald-300 bg-emerald-500/10 border-emerald-500/30'
                            const terms: string[] = h.matched_terms || []
                            const ocrVal = h.ocr_avg_conf ?? h['OCR Conf (%)']
                            return (
                              <tr
                                key={rowId}
                                onClick={() => void selectHistoryRow(h)}
                                className={`cursor-pointer transition-colors ${
                                  isSelected ? 'bg-[#171922]' : 'hover:bg-white/[0.03]'
                                }`}
                              >
                                <td className="py-2.5 pr-3 font-mono-code text-[11px] text-zinc-500 whitespace-nowrap align-top">
                                  <div>{h.scanned_at || h.Timestamp}</div>
                                  <div className="text-[10px] text-zinc-600">#{rowId}</div>
                                </td>
                                <td className="py-2.5 pr-3 align-top">
                                  <div className="font-medium text-zinc-200 max-w-[200px] truncate" title={h.product_name || h['Product / Label']}>
                                    {h.product_name || h['Product / Label']}
                                  </div>
                                  <div className="flex flex-wrap items-center gap-1 mt-1">
                                    <span className="px-1.5 py-0.5 rounded bg-white/[0.05] text-[10px] text-zinc-400">
                                      {h.source_type || h.Source}
                                    </span>
                                    {h.profile_name && (
                                      <span className="px-1.5 py-0.5 rounded bg-white/[0.04] text-[10px] text-zinc-500 truncate max-w-[120px]">
                                        {h.profile_name}
                                      </span>
                                    )}
                                  </div>
                                </td>
                                <td className="py-2.5 pr-3 align-top">
                                  <span className={`inline-block px-2 py-0.5 rounded border font-mono-code text-[10px] ${verdictColor}`}>
                                    {verdict}
                                  </span>
                                  {((h.precautionary_count || 0) > 0 || (h.contradictions?.length || 0) > 0) && (
                                    <div className="flex items-center gap-1.5 mt-1 text-[10px] text-amber-400 font-mono-code">
                                      {(h.precautionary_count || 0) > 0 && <span>+{h.precautionary_count} adv</span>}
                                      {(h.contradictions?.length || 0) > 0 && <span>{h.contradictions.length} conflict</span>}
                                    </div>
                                  )}
                                </td>
                                <td className="py-2.5 pr-3 align-top">
                                  {terms.length ? (
                                    <div className="flex flex-wrap gap-1 max-w-[170px]">
                                      {terms.slice(0, 3).map((t: string, idx: number) => (
                                        <span
                                          key={`${rowId}-${t}-${idx}`}
                                          className="px-1.5 py-0.5 rounded bg-[#D95B1C]/15 border border-[#D95B1C]/25 text-[10px] text-[#FDBA74] font-mono-code"
                                        >
                                          {t}
                                        </span>
                                      ))}
                                      {terms.length > 3 && (
                                        <span className="text-[10px] text-zinc-500 font-mono-code">+{terms.length - 3}</span>
                                      )}
                                    </div>
                                  ) : (
                                    <span className="text-zinc-600 font-mono-code text-[11px]">—</span>
                                  )}
                                </td>
                                <td className="py-2.5 pr-2 font-mono-code text-right align-top whitespace-nowrap">
                                  <div className="text-zinc-300">{ocrVal !== null && ocrVal !== undefined && ocrVal !== '-' ? `${ocrVal}%` : '-'}</div>
                                  {h.quality_score !== null && h.quality_score !== undefined && (
                                    <div className="text-[10px] text-zinc-500">Q:{h.quality_score}</div>
                                  )}
                                </td>
                                <td className="py-2.5 pl-2 align-top text-right whitespace-nowrap">
                                  <div className="inline-flex items-center gap-1">
                                    <button
                                      type="button"
                                      onClick={(e) => {
                                        e.stopPropagation()
                                        void selectHistoryRow(h)
                                      }}
                                      title="Inspect full scan record"
                                      className={`p-1 rounded transition-colors ${
                                        isSelected ? 'text-[#E06825] bg-[#D95B1C]/15' : 'text-zinc-500 hover:text-white'
                                      }`}
                                    >
                                      <Eye size={13} />
                                    </button>
                                    <button
                                      type="button"
                                      onClick={(e) => void handleDeleteHistoryRow(e, rowId)}
                                      title="Delete scan entry"
                                      className="p-1 rounded text-zinc-500 hover:text-red-400 transition-colors"
                                    >
                                      <Trash2 size={13} />
                                    </button>
                                  </div>
                                </td>
                              </tr>
                            )
                          })}
                        </tbody>
                      </table>
                    </div>
                  </>
                ) : (
                  <div className="py-12 text-center text-xs text-zinc-500">
                    {historyRows.length
                      ? 'No scan history entries match your current filter.'
                      : 'No scans logged yet. Upload a label, capture a photo, or verify ingredient text to populate audit history.'}
                  </div>
                )}
              </div>
            </div>

            <div className="lg:col-span-4 flex flex-col gap-4">
              <div className="bg-[#101115] border border-white/[0.08] rounded-xl p-5">
                <div className="flex items-center gap-2 text-sm font-medium text-[#E4E4E7] mb-3">
                  <BarChart3 size={15} className="text-[#D95B1C]" /> BCS586 12-Label Benchmark
                </div>
                {benchmarkData?.metrics ? (
                  <div className="grid grid-cols-3 gap-2.5 text-center">
                    {[
                      ['Verdict Acc', `${benchmarkData.metrics.verdict_accuracy}%`],
                      ['F1-Score', `${benchmarkData.metrics.f1_score}%`],
                      ['Uncertain Recall', `${benchmarkData.metrics.uncertainty_recall}%`],
                    ].map(([k, v]) => (
                      <div key={k} className="rounded-lg bg-[#0B0B0E] border border-white/[0.06] p-3">
                        <div className="text-[10px] text-zinc-500 uppercase">{k}</div>
                        <div className="text-base font-medium font-mono-code text-[#E06825] mt-1">{v}</div>
                      </div>
                    ))}
                  </div>
                ) : (
                  <div className="text-xs text-zinc-500">Loading benchmark metrics...</div>
                )}
              </div>
            </div>

            {/* Detailed Audit Record Inspector */}
            {selectedHistoryDetail && (
              <div className="lg:col-span-12 bg-[#101115] border border-white/[0.08] rounded-xl p-3.5 sm:p-5 space-y-5">
                <div className="flex flex-wrap items-start justify-between gap-3 border-b border-white/[0.08] pb-4">
                  <div>
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-mono-code text-[11px] text-zinc-500">
                        AUDIT #{selectedHistoryDetail.id ?? selectedHistoryDetail.ID}
                      </span>
                      <span className="px-2 py-0.5 rounded bg-white/[0.06] text-[11px] text-zinc-300">
                        {selectedHistoryDetail.source_type || selectedHistoryDetail.Source}
                      </span>
                      <span className="px-2 py-0.5 rounded bg-white/[0.04] font-mono-code text-[11px] text-zinc-400">
                        {selectedHistoryDetail.engine_mode || selectedHistoryDetail.Engine}
                        {selectedHistoryDetail.fuzzy_threshold ? ` (≥${selectedHistoryDetail.fuzzy_threshold}%)` : ''}
                      </span>
                      <span className="font-mono-code text-[11px] text-zinc-500">
                        {selectedHistoryDetail.scanned_at || selectedHistoryDetail.Timestamp}
                      </span>
                    </div>
                    <h4 className="text-base font-medium text-white mt-1.5">
                      {selectedHistoryDetail.product_name || selectedHistoryDetail['Product / Label']}
                    </h4>
                    {selectedHistoryDetail.summary && (
                      <p className="text-xs text-zinc-400 mt-1 max-w-3xl">{selectedHistoryDetail.summary}</p>
                    )}
                    {!selectedHistoryDetail.is_detailed && (
                      <p className="text-[11px] text-zinc-500 italic mt-1">
                        Legacy summary record (logged before full-detail SQLite audit storage was enabled).
                      </p>
                    )}
                  </div>

                  <div className="flex flex-wrap items-center gap-2">
                    <span className="px-3 py-1 rounded-md border border-[#D95B1C]/40 bg-[#D95B1C]/15 font-mono-code text-xs text-[#FDBA74]">
                      {selectedHistoryDetail.verdict || selectedHistoryDetail.Verdict}
                    </span>
                    <button
                      type="button"
                      onClick={() => void handleDownloadHistoryPdf(selectedHistoryDetail)}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md border border-white/15 bg-[#181920] hover:border-white/30 text-xs text-zinc-200 transition-colors"
                    >
                      <FileDown size={13} /> Export PDF
                    </button>
                  </div>
                </div>

                {/* Telemetry Strip */}
                <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5">
                  <div className="rounded-lg bg-[#0B0B0E] border border-white/[0.06] p-3">
                    <div className="text-[10px] text-zinc-500 uppercase">OCR Confidence</div>
                    <div className="text-sm font-mono-code text-white mt-1">
                      {selectedHistoryDetail.ocr_avg_conf !== null && selectedHistoryDetail.ocr_avg_conf !== undefined
                        ? `${selectedHistoryDetail.ocr_avg_conf}%`
                        : '-'}
                    </div>
                    {selectedHistoryDetail.ocr_stats?.raw_avg_confidence !== undefined &&
                      selectedHistoryDetail.ocr_stats?.raw_avg_confidence !== selectedHistoryDetail.ocr_avg_conf && (
                        <div className="text-[10px] text-zinc-500 font-mono-code">
                          Raw: {selectedHistoryDetail.ocr_stats.raw_avg_confidence}%
                        </div>
                      )}
                  </div>
                  <div className="rounded-lg bg-[#0B0B0E] border border-white/[0.06] p-3">
                    <div className="text-[10px] text-zinc-500 uppercase">Image Quality</div>
                    <div className="text-sm font-mono-code text-white mt-1">
                      {selectedHistoryDetail.quality_score !== null && selectedHistoryDetail.quality_score !== undefined
                        ? `${selectedHistoryDetail.quality_score}/100`
                        : '-'}
                    </div>
                    {selectedHistoryDetail.quality_stats?.status && (
                      <div className="text-[10px] text-zinc-500 truncate">{selectedHistoryDetail.quality_stats.status}</div>
                    )}
                  </div>
                  <div className="rounded-lg bg-[#0B0B0E] border border-white/[0.06] p-3">
                    <div className="text-[10px] text-zinc-500 uppercase">Words / Variant</div>
                    <div className="text-sm font-mono-code text-white mt-1">
                      {selectedHistoryDetail.ocr_stats?.total_words ?? '-'} words
                    </div>
                    <div className="text-[10px] text-zinc-500 font-mono-code truncate">
                      {selectedHistoryDetail.ocr_stats?.selected_variant || '-'}
                    </div>
                  </div>
                  <div className="rounded-lg bg-[#0B0B0E] border border-white/[0.06] p-3">
                    <div className="text-[10px] text-zinc-500 uppercase">Expiry / Shelf</div>
                    <div className="text-sm font-mono-code text-white mt-1">
                      {selectedHistoryDetail.expiry_date || 'Not Found'}
                    </div>
                    <div className="text-[10px] text-zinc-500 truncate">
                      {selectedHistoryDetail.expiry_status || '-'}
                    </div>
                  </div>
                  <div className="rounded-lg bg-[#0B0B0E] border border-white/[0.06] p-3">
                    <div className="text-[10px] text-zinc-500 uppercase">Profile Checked</div>
                    <div className="text-xs font-medium text-white mt-1 truncate">
                      {selectedHistoryDetail.profile_name || 'Custom / Unspecified'}
                    </div>
                    <div className="text-[10px] text-zinc-500 font-mono-code">
                      {selectedHistoryDetail.active_allergens?.length
                        ? `${selectedHistoryDetail.active_allergens.length} allergens`
                        : 'Summary only'}
                    </div>
                  </div>
                  <div className="rounded-lg bg-[#0B0B0E] border border-white/[0.06] p-3">
                    <div className="text-[10px] text-zinc-500 uppercase">Detections</div>
                    <div className="text-sm font-mono-code text-[#E06825] mt-1">
                      {selectedHistoryDetail.matches?.length || selectedHistoryDetail.matched_terms?.length || 0} direct
                    </div>
                    <div className="text-[10px] text-zinc-500 font-mono-code">
                      {selectedHistoryDetail.precautionary_count || 0} advisory · {selectedHistoryDetail.chemical_formulas?.length || 0} chem
                    </div>
                  </div>
                </div>

                {/* Main Detail Grid */}
                <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
                  {/* Left: Evidence Breakdown + Alerts + Extracted Text */}
                  <div className="lg:col-span-8 space-y-4">
                    {/* Profile Allergens Checked */}
                    {selectedHistoryDetail.active_allergens?.length > 0 && (
                      <div className="rounded-lg bg-[#0B0B0E] border border-white/[0.06] p-3.5">
                        <div className="text-[11px] font-medium text-zinc-400 uppercase tracking-wider mb-2">
                          Allergens Screened ({selectedHistoryDetail.active_allergens.length})
                        </div>
                        <div className="flex flex-wrap gap-1.5">
                          {selectedHistoryDetail.active_allergens.map((k: string) => {
                            const hit = (selectedHistoryDetail.matches || []).some((m: any) => m.category_key === k)
                            return (
                              <span
                                key={k}
                                className={`px-2 py-0.5 rounded text-[11px] font-mono-code border ${
                                  hit
                                    ? 'bg-[#D95B1C]/20 border-[#D95B1C]/50 text-[#FDBA74]'
                                    : 'bg-white/[0.03] border-white/[0.08] text-zinc-400'
                                }`}
                              >
                                {CATEGORY_LABEL_MAP[k] || k}
                              </span>
                            )
                          })}
                          {(selectedHistoryDetail.custom_keywords || []).map((kw: string) => (
                            <span
                              key={`kw-${kw}`}
                              className="px-2 py-0.5 rounded text-[11px] font-mono-code border border-sky-500/30 bg-sky-500/10 text-sky-300"
                            >
                              custom: {kw}
                            </span>
                          ))}
                        </div>
                      </div>
                    )}

                    {/* Matched Allergens Detailed Cards */}
                    <div className="rounded-lg bg-[#0B0B0E] border border-white/[0.06] p-3.5">
                      <div className="text-[11px] font-medium text-zinc-400 uppercase tracking-wider mb-2.5">
                        Matched Allergen Evidence
                      </div>
                      {selectedHistoryDetail.matches?.length > 0 ? (
                        <div className="space-y-2.5">
                          {selectedHistoryDetail.matches.map((m: MatchRule, idx: number) => (
                            <div
                              key={`${m.category_key}-${m.matched_term}-${idx}`}
                              className="rounded-lg bg-[#121319] border border-[#D95B1C]/25 p-3 text-xs space-y-1.5"
                            >
                              <div className="flex flex-wrap items-center justify-between gap-2">
                                <div className="flex items-center gap-2">
                                  <span className="font-medium text-white">{m.category_name}</span>
                                  <span className="px-1.5 py-0.5 rounded bg-[#D95B1C]/20 text-[#FDBA74] font-mono-code text-[10px]">
                                    {m.matched_term}
                                  </span>
                                  {m.canonical_synonym && m.canonical_synonym.toLowerCase() !== m.matched_term.toLowerCase() && (
                                    <span className="text-[11px] text-zinc-400 font-mono-code">
                                      → {m.canonical_synonym}
                                    </span>
                                  )}
                                </div>
                                <div className="flex items-center gap-2 font-mono-code text-[10px]">
                                  <span className="text-zinc-400">{m.match_type}</span>
                                  <span className="text-[#E06825]">{m.confidence_score}%</span>
                                  <span className="px-1.5 py-0.5 rounded bg-white/[0.05] text-zinc-300">{m.severity}</span>
                                </div>
                              </div>
                              {m.evidence_context && (
                                <div className="text-[11px] text-zinc-300 bg-[#09090C] border border-white/[0.05] rounded px-2.5 py-1.5 font-mono-code">
                                  “{m.evidence_context}”
                                </div>
                              )}
                              {m.clinical_note && <div className="text-[11px] text-zinc-400">{m.clinical_note}</div>}
                            </div>
                          ))}
                        </div>
                      ) : selectedHistoryDetail.matched_terms?.length > 0 ? (
                        <div className="flex flex-wrap gap-1.5">
                          {selectedHistoryDetail.matched_terms.map((t: string, idx: number) => (
                            <span
                              key={`legacy-term-${idx}`}
                              className="px-2 py-0.5 rounded bg-[#D95B1C]/15 border border-[#D95B1C]/30 text-xs text-[#FDBA74] font-mono-code"
                            >
                              {t} ({selectedHistoryDetail.matched_categories?.[idx] || 'Allergen'})
                            </span>
                          ))}
                        </div>
                      ) : (
                        <div className="text-xs text-zinc-500">No direct allergen matches recorded for this scan.</div>
                      )}
                    </div>

                    {/* Precautionary, Contradictions, Uncertainty & Chemical Formulas */}
                    {(selectedHistoryDetail.precautionary?.length > 0 ||
                      selectedHistoryDetail.contradictions?.length > 0 ||
                      selectedHistoryDetail.uncertainty_reasons?.length > 0 ||
                      selectedHistoryDetail.chemical_formulas?.length > 0) && (
                      <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                        {selectedHistoryDetail.precautionary?.length > 0 && (
                          <div className="rounded-lg bg-amber-950/20 border border-amber-500/25 p-3 text-xs space-y-1.5">
                            <div className="flex items-center gap-1.5 font-medium text-amber-300">
                              <AlertTriangle size={13} /> Precautionary Advisories ({selectedHistoryDetail.precautionary.length})
                            </div>
                            {selectedHistoryDetail.precautionary.map((p: any, idx: number) => (
                              <div key={idx} className="text-[11px] text-zinc-300 border-t border-amber-500/15 pt-1.5">
                                <div>“{p.phrase || p.evidence_context}”</div>
                                {p.affected_categories?.length > 0 && (
                                  <div className="text-amber-300 font-mono-code mt-0.5">
                                    Affects: {p.affected_categories.join(', ')}
                                  </div>
                                )}
                              </div>
                            ))}
                          </div>
                        )}

                        {selectedHistoryDetail.contradictions?.length > 0 && (
                          <div className="rounded-lg bg-red-950/25 border border-red-500/30 p-3 text-xs space-y-1.5">
                            <div className="flex items-center gap-1.5 font-medium text-red-300">
                              <AlertTriangle size={13} /> Claim Contradictions ({selectedHistoryDetail.contradictions.length})
                            </div>
                            {selectedHistoryDetail.contradictions.map((c: string, idx: number) => (
                              <div key={idx} className="text-[11px] text-red-200 border-t border-red-500/15 pt-1.5">
                                {c}
                              </div>
                            ))}
                          </div>
                        )}

                        {selectedHistoryDetail.uncertainty_reasons?.length > 0 && (
                          <div className="rounded-lg bg-amber-950/20 border border-amber-500/25 p-3 text-xs space-y-1.5">
                            <div className="flex items-center gap-1.5 font-medium text-amber-300">
                              <AlertTriangle size={13} /> Verification Uncertainty Gates
                            </div>
                            {selectedHistoryDetail.uncertainty_reasons.map((u: string, idx: number) => (
                              <div key={idx} className="text-[11px] text-zinc-300 border-t border-amber-500/15 pt-1.5">
                                {u}
                              </div>
                            ))}
                          </div>
                        )}

                        {selectedHistoryDetail.chemical_formulas?.length > 0 && (
                          <div className="rounded-lg bg-[#0B0B0E] border border-white/[0.06] p-3 text-xs space-y-1.5">
                            <div className="font-medium text-zinc-300">
                              Chemical Formulas &amp; Additives ({selectedHistoryDetail.chemical_formulas.length})
                            </div>
                            <div className="flex flex-wrap gap-1.5">
                              {selectedHistoryDetail.chemical_formulas.map((f: any, idx: number) => (
                                <span
                                  key={idx}
                                  className="px-2 py-0.5 rounded bg-white/[0.05] border border-white/10 font-mono-code text-[11px] text-zinc-200"
                                >
                                  {f.formula || f.raw_formula}
                                  {f.name ? ` · ${f.name}` : ''}
                                </span>
                              ))}
                            </div>
                          </div>
                        )}
                      </div>
                    )}

                    {/* Stored Extracted & Cleaned Text */}
                    <div className="rounded-lg bg-[#0B0B0E] border border-white/[0.06] p-3.5 space-y-2.5">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex items-center gap-1.5 text-[11px] font-medium text-zinc-400 uppercase tracking-wider">
                          <FileText size={12} /> Stored Extracted Label / Ingredient Text
                        </div>
                        <div className="flex items-center gap-2">
                          {selectedHistoryDetail.date_stats?.status_message && (
                            <span className="text-[11px] font-mono-code text-zinc-400">
                              {selectedHistoryDetail.date_stats.status_message}
                            </span>
                          )}
                          {selectedHistoryDetail.highlighted_html && (
                            <div className="inline-flex rounded bg-[#181920] p-0.5 border border-white/10 text-[10px]">
                              <button
                                type="button"
                                onClick={() => setHistoryTextMode('highlighted')}
                                className={`px-2 py-0.5 rounded transition-colors ${
                                  historyTextMode === 'highlighted' ? 'bg-white/10 text-white' : 'text-zinc-400 hover:text-zinc-200'
                                }`}
                              >
                                Highlighted
                              </button>
                              <button
                                type="button"
                                onClick={() => setHistoryTextMode('raw')}
                                className={`px-2 py-0.5 rounded transition-colors ${
                                  historyTextMode === 'raw' ? 'bg-white/10 text-white' : 'text-zinc-400 hover:text-zinc-200'
                                }`}
                              >
                                Raw Text
                              </button>
                            </div>
                          )}
                        </div>
                      </div>
                      {selectedHistoryDetail.highlighted_html && historyTextMode === 'highlighted' ? (
                        <div
                          className="text-xs leading-relaxed text-zinc-200 font-mono-code whitespace-pre-wrap bg-[#070709] border border-white/[0.05] rounded-md p-3 max-h-[240px] overflow-y-auto [&_span]:!bg-amber-500/20 [&_span]:!text-amber-200 [&_mark]:!px-1.5 [&_mark]:!py-0.5"
                          dangerouslySetInnerHTML={{ __html: selectedHistoryDetail.highlighted_html }}
                        />
                      ) : selectedHistoryDetail.extracted_text ? (
                        <pre className="whitespace-pre-wrap break-words font-mono-code text-[11px] leading-relaxed text-zinc-300 bg-[#070709] border border-white/[0.05] rounded-md p-3 max-h-[240px] overflow-y-auto">
                          {selectedHistoryDetail.extracted_text}
                        </pre>
                      ) : (
                        <div className="text-xs text-zinc-500 italic">
                          No extracted text stored for this entry.
                        </div>
                      )}
                      {selectedHistoryDetail.quality_stats?.issues?.length > 0 && (
                        <div className="text-[11px] text-amber-300 pt-1">
                          Quality issues: {selectedHistoryDetail.quality_stats.issues.join(' · ')}
                        </div>
                      )}
                    </div>
                  </div>

                  {/* Right: Stored Evidence Thumbnail & ML Probabilities */}
                  <div className="lg:col-span-4 space-y-4">
                    <div className="rounded-lg bg-[#0B0B0E] border border-white/[0.06] p-3.5">
                      <div className="flex items-center justify-between gap-2 mb-2.5">
                        <div className="text-[11px] font-medium text-zinc-400 uppercase tracking-wider">
                          Stored Evidence Snapshot
                        </div>
                        {(selectedHistoryDetail.original_image || selectedHistoryDetail.evidence_image) && (
                          <div className="inline-flex rounded bg-[#181920] p-0.5 border border-white/10 text-[10px]">
                            <button
                              type="button"
                              onClick={() => setHistoryImageMode('overlay')}
                              className={`px-2 py-0.5 rounded transition-colors ${
                                historyImageMode === 'overlay' ? 'bg-white/10 text-white' : 'text-zinc-400 hover:text-zinc-200'
                              }`}
                            >
                              Overlay
                            </button>
                            <button
                              type="button"
                              onClick={() => setHistoryImageMode('original')}
                              className={`px-2 py-0.5 rounded transition-colors ${
                                historyImageMode === 'original' ? 'bg-white/10 text-white' : 'text-zinc-400 hover:text-zinc-200'
                              }`}
                            >
                              Original
                            </button>
                          </div>
                        )}
                      </div>
                      {historyDetailLoading ? (
                        <div className="py-12 text-center text-xs text-zinc-500">Loading stored evidence image...</div>
                      ) : selectedHistoryDetail.original_image ? (
                        <div className="flex justify-center bg-black rounded-md border border-white/10 overflow-hidden">
                          <div className="relative inline-block max-w-full">
                            <img
                              src={selectedHistoryDetail.original_image}
                              alt={selectedHistoryDetail.product_name || 'Evidence label'}
                              className="block max-h-[320px] w-auto max-w-full select-none"
                            />
                            {historyImageMode === 'overlay' &&
                              selectedHistoryDetail.image_width &&
                              selectedHistoryDetail.image_height &&
                              historySvgBoxes.length > 0 && (
                                <svg
                                  viewBox={`0 0 ${selectedHistoryDetail.image_width} ${selectedHistoryDetail.image_height}`}
                                  className="absolute inset-0 w-full h-full pointer-events-none"
                                  preserveAspectRatio="xMidYMid meet"
                                >
                                  {historySvgBoxes
                                    .filter(
                                      (mb) =>
                                        mb.kind !== 'uncertain' ||
                                        (selectedHistoryDetail.verdict || selectedHistoryDetail.Verdict) === 'UNABLE_TO_VERIFY'
                                    )
                                    .map((mb, i) => {
                                      const strokeColor =
                                        mb.kind === 'allergen'
                                          ? i % 2 === 0
                                            ? '#A62B2B'
                                            : '#C45B20'
                                          : mb.kind === 'formula'
                                            ? '#8B5CF6'
                                            : mb.kind === 'uncertain' || mb.kind === 'precautionary'
                                              ? '#D97706'
                                              : '#0284C7'
                                      return (
                                        <rect
                                          key={mb.id}
                                          x={mb.x - 3}
                                          y={mb.y - 3}
                                          width={mb.width + 6}
                                          height={mb.height + 6}
                                          rx={5}
                                          fill={strokeColor}
                                          fillOpacity={0.08}
                                          stroke={strokeColor}
                                          strokeWidth={2.1}
                                          strokeDasharray={
                                            mb.kind === 'uncertain' ? '5 3' : mb.kind === 'formula' ? '3 2' : undefined
                                          }
                                        />
                                      )
                                    })}
                                </svg>
                              )}
                          </div>
                        </div>
                      ) : selectedHistoryDetail.evidence_image ? (
                        <img
                          src={selectedHistoryDetail.evidence_image}
                          alt={selectedHistoryDetail.product_name || 'Evidence label'}
                          className="w-full rounded-md border border-white/10 object-contain max-h-[320px] bg-black"
                        />
                      ) : (
                        <div className="py-10 text-center text-xs text-zinc-500 border border-dashed border-white/10 rounded-md">
                          No image snapshot stored for this entry.
                        </div>
                      )}
                    </div>

                    {selectedHistoryDetail.ml_probs && Object.keys(selectedHistoryDetail.ml_probs).length > 0 && (
                      <div className="rounded-lg bg-[#0B0B0E] border border-white/[0.06] p-3.5">
                        <div className="text-[11px] font-medium text-zinc-400 uppercase tracking-wider mb-2.5">
                          Classical ML Risk Probabilities
                        </div>
                        <div className="space-y-2">
                          {Object.entries(selectedHistoryDetail.ml_probs)
                            .sort(([, a]: any, [, b]: any) => Number(b) - Number(a))
                            .slice(0, 6)
                            .map(([k, v]: [string, any]) => {
                              const pct = Math.round(Number(v) * 100)
                              return (
                                <div key={k} className="space-y-1">
                                  <div className="flex justify-between text-[11px]">
                                    <span className="text-zinc-300">{CATEGORY_LABEL_MAP[k] || k}</span>
                                    <span className="font-mono-code text-zinc-400">{pct}%</span>
                                  </div>
                                  <div className="h-1.5 rounded-full bg-white/[0.06] overflow-hidden">
                                    <div
                                      className="h-full rounded-full bg-[#D95B1C]"
                                      style={{ width: `${Math.min(100, Math.max(2, pct))}%` }}
                                    />
                                  </div>
                                </div>
                              )
                            })}
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              </div>
            )}
          </div>
        )}

        {/* ==================== ALLERGENS TAB (33 WORLDWIDE CATEGORIES + CALIBRATION + DICTIONARY) ==================== */}
        {topNav === 'allergens' && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
            <div className="lg:col-span-6 bg-[#101115] border border-white/[0.08] rounded-xl p-5 flex flex-col gap-5">
              <div>
                <div className="flex items-center justify-between gap-2 mb-2.5">
                  <h3 className="text-sm font-medium text-[#E4E4E7]">
                    Worldwide Allergen Categories ({ALL_ALLERGENS.length} Standards · US / EU / FSSAI / JP / KR)
                  </h3>
                  <span className="text-[11px] text-zinc-400 shrink-0">
                    {selectedAllergens.length}/{ALL_ALLERGENS.length} active
                  </span>
                </div>
                <div className="flex flex-wrap items-center gap-1.5 mb-3">
                  {profiles.map((preset) => (
                    <button
                      key={preset.name}
                      onClick={() => applyAllergenSelection(preset.allergens, preset.name, preset.custom_keywords)}
                      className={`px-2 py-0.5 rounded text-[11px] border transition-colors ${
                        activeProfileName === preset.name
                          ? 'border-[#A94918] bg-[#19120D] text-[#E06825]'
                          : 'border-white/[0.08] bg-[#181920] text-zinc-400 hover:text-zinc-200'
                      }`}
                    >
                      {preset.name}
                    </button>
                  ))}
                  <button
                    onClick={() => applyAllergenSelection(ALL_ALLERGENS.map((a) => a.key))}
                    className="px-2 py-0.5 rounded text-[11px] border border-white/[0.08] bg-[#181920] text-zinc-300 hover:border-white/25 transition-colors"
                  >
                    Select All ({ALL_ALLERGENS.length})
                  </button>
                  <button
                    onClick={() => applyAllergenSelection([])}
                    className="px-2 py-0.5 rounded text-[11px] border border-white/[0.08] bg-[#181920] text-zinc-500 hover:text-zinc-300 transition-colors"
                  >
                    Clear
                  </button>
                </div>
                <div className="flex flex-wrap gap-2">
                  {ALL_ALLERGENS.map((item) => {
                    const active = selectedAllergens.includes(item.key)
                    return (
                      <button
                        key={item.key}
                        onClick={() => toggleAllergen(item.key)}
                        className={`px-3 py-1.5 rounded-full text-xs font-medium border transition-colors ${
                          active
                            ? 'border-[#A94918] bg-[#19120D] text-white'
                            : 'border-white/[0.07] bg-[#1C1D24] text-zinc-500 hover:text-zinc-300'
                        }`}
                      >
                        {item.label}
                      </button>
                    )
                  })}
                </div>
              </div>

              <div className="pt-4 border-t border-white/[0.07] space-y-2.5">
                <div className="flex items-baseline justify-between gap-3">
                  <div>
                    <h4 className="text-xs font-medium text-zinc-300 uppercase tracking-wider">Personal ingredient watchlist</h4>
                    <p className="mt-1 text-[11px] leading-4 text-zinc-500">
                      Add a word or phrase to flag in every scan. It is matched exactly and shown as a user-defined alert; it is not a regulated allergen category.
                    </p>
                  </div>
                  <span className="shrink-0 text-[10px] font-mono-code text-violet-300">{customKeywords.length} active</span>
                </div>
                <div className="flex gap-2">
                  <input
                    value={newCustomKeyword}
                    onChange={(e) => setNewCustomKeyword(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') {
                        e.preventDefault()
                        addCustomKeyword()
                      }
                    }}
                    placeholder="e.g. monk fruit, caffeine, a personal trigger"
                    maxLength={80}
                    className="min-w-0 flex-1 bg-[#09090C] border border-white/10 rounded-md px-3 py-1.5 text-xs text-white placeholder:text-zinc-600 focus:outline-none focus:border-violet-400/70"
                  />
                  <button
                    onClick={addCustomKeyword}
                    className="inline-flex items-center gap-1 px-3 py-1.5 rounded-md bg-violet-500/80 hover:bg-violet-400 text-white text-xs font-medium transition-colors"
                  >
                    <Plus size={12} /> Add
                  </button>
                </div>
                {customKeywords.length > 0 && (
                  <div className="flex flex-wrap gap-1.5">
                    {customKeywords.map((keyword) => (
                      <button
                        key={`watch-${keyword}`}
                        onClick={() => removeCustomKeyword(keyword)}
                        title="Remove watch term"
                        className="inline-flex items-center gap-1 rounded-full border border-violet-400/35 bg-violet-500/[0.10] px-2.5 py-1 text-[11px] text-violet-100 hover:bg-violet-500/[0.18] transition-colors"
                      >
                        {keyword} <X size={11} />
                      </button>
                    ))}
                  </div>
                )}
              </div>

              <div className="pt-4 border-t border-white/[0.07] space-y-3 text-xs text-zinc-300">
                <h4 className="text-xs font-medium text-zinc-400 uppercase tracking-wider">OCR Calibration</h4>
                <label className="flex items-center justify-between">
                  <span>Fuzzy Levenshtein Typo Repair</span>
                  <input type="checkbox" checked={enableFuzzy} onChange={(e) => setEnableFuzzy(e.target.checked)} className="accent-[#C84E16]" />
                </label>
                <div>
                  <div className="flex justify-between mb-1 text-zinc-400">
                    <span>Fuzzy Match Threshold</span>
                    <span className="font-mono-code text-[#E06825]">{fuzzyThreshold}%</span>
                  </div>
                  <input
                    type="range"
                    min={80}
                    max={95}
                    value={fuzzyThreshold}
                    onChange={(e) => setFuzzyThreshold(Number(e.target.value))}
                    className="w-full accent-[#C84E16]"
                  />
                </div>
                <label className="flex items-center justify-between">
                  <span>Automated Expiry Date Extraction</span>
                  <input type="checkbox" checked={enableExpiry} onChange={(e) => setEnableExpiry(e.target.checked)} className="accent-[#C84E16]" />
                </label>
              </div>
            </div>

            <div className="lg:col-span-6 bg-[#101115] border border-white/[0.08] rounded-xl p-5 flex flex-col justify-between gap-4">
              <div>
                <h3 className="text-sm font-medium text-[#E4E4E7] mb-3">SQLite Allergen Synonym Dictionary</h3>
                <div className="relative mb-3">
                  <Search size={13} className="absolute left-3 top-2.5 text-zinc-500" />
                  <input
                    value={taxQuery}
                    onChange={(e) => {
                      setTaxQuery(e.target.value)
                      loadTaxonomy(e.target.value)
                    }}
                    placeholder="Search synonyms (caseinate, maida, tahini, E220)..."
                    className="w-full bg-[#09090C] border border-white/10 rounded-md pl-8 pr-3 py-1.5 text-xs text-white focus:outline-none focus:border-[#D95B1C]"
                  />
                </div>
                <div className="max-h-48 overflow-y-auto border border-white/[0.06] rounded-lg p-2 bg-[#0B0B0E] mb-3 divide-y divide-white/[0.04]">
                  {taxResults.slice(0, 35).map((r, i) => (
                    <div key={i} className="flex justify-between text-xs px-2 py-1.5">
                      <span className="font-mono-code text-[#E06825]">{r.synonym}</span>
                      <span className="text-zinc-400">{r.category_name}</span>
                    </div>
                  ))}
                </div>
                <div className="flex gap-2">
                  <select
                    value={newSynCat}
                    onChange={(e) => setNewSynCat(e.target.value)}
                    className="bg-[#09090C] border border-white/10 rounded-md px-2.5 py-1.5 text-xs text-white"
                  >
                    {ALL_ALLERGENS.map((p) => (
                      <option key={p.key} value={p.key}>
                        {p.label}
                      </option>
                    ))}
                  </select>
                  <input
                    value={newSynTerm}
                    onChange={(e) => setNewSynTerm(e.target.value)}
                    placeholder="Add custom synonym..."
                    className="flex-1 bg-[#09090C] border border-white/10 rounded-md px-3 py-1.5 text-xs text-white"
                  />
                  <button
                    onClick={async () => {
                      if (!newSynTerm.trim()) return
                      await fetch('/api/taxonomy/synonym', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ category_key: newSynCat, synonym: newSynTerm.trim() }),
                      })
                      setNewSynTerm('')
                      loadTaxonomy(taxQuery)
                    }}
                    className="inline-flex items-center gap-1 px-3 py-1.5 rounded-md bg-[#C84E16] text-white text-xs font-medium"
                  >
                    <Plus size={12} /> Add
                  </button>
                </div>
              </div>
            </div>
          </div>
        )}
      </motion.main>

      {/* ==================== FOOTER ==================== */}
      <footer className="py-3.5 px-6 text-center text-xs text-zinc-500">
        Supports careful label reading. Not medical advice.
      </footer>
    </motion.div>
  )
}
