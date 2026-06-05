export type NumericDomain = [number, number];

interface PaddedDomainOptions {
  fallback?: NumericDomain;
  minPadding?: number;
  paddingRatio?: number;
  clampMin?: number;
  clampMax?: number;
}

export function finiteValues(values: Array<number | null | undefined>): number[] {
  return values.filter((value): value is number => (
    typeof value === 'number' && Number.isFinite(value)
  ));
}

export function paddedDomain(
  values: Array<number | null | undefined>,
  {
    fallback = [0, 1],
    minPadding = 0.02,
    paddingRatio = 0.12,
    clampMin,
    clampMax,
  }: PaddedDomainOptions = {}
): NumericDomain {
  const finite = finiteValues(values);
  if (!finite.length) return fallback;

  const min = Math.min(...finite);
  const max = Math.max(...finite);
  const span = max - min;
  const padding = span > 0
    ? Math.max(span * paddingRatio, minPadding)
    : Math.max(Math.abs(max) * paddingRatio, minPadding);

  let lower = min - padding;
  let upper = max + padding;

  if (typeof clampMin === 'number') lower = Math.max(clampMin, lower);
  if (typeof clampMax === 'number') upper = Math.min(clampMax, upper);

  if (lower >= upper) {
    lower = Math.min(min, fallback[0]);
    upper = Math.max(max, fallback[1]);
  }

  return [lower, upper];
}
