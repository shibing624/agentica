export function stepSlideIndex(current: number, delta: number, total: number): number {
  if (total <= 0) return 0;
  const normalized = ((current % total) + total) % total;
  return (normalized + delta % total + total) % total;
}
