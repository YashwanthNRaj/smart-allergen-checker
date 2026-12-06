let allergensPromise: Promise<any> | null = null
let cachedAllergens: any = null

export function getPrefetchedAllergens(): Promise<any> {
  if (cachedAllergens) return Promise.resolve(cachedAllergens)
  if (!allergensPromise) {
    allergensPromise = fetch('/api/allergens')
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        cachedAllergens = d
        return d
      })
      .catch(() => null)
  }
  return allergensPromise
}

export function warmDashboardData(): void {
  const trigger = () => {
    void getPrefetchedAllergens()
  }
  if (typeof window !== 'undefined' && 'requestIdleCallback' in window) {
    ;(window as unknown as { requestIdleCallback: (cb: () => void, opts?: { timeout: number }) => void }).requestIdleCallback(
      trigger,
      { timeout: 600 }
    )
  } else {
    setTimeout(trigger, 350)
  }
}
