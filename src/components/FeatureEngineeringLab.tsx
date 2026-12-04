import { useMemo } from 'react';
import { motion } from 'motion/react';
import {
  ALL_MODEL_FEATURES,
  CALIFORNIA_HOUSING_RECORDS,
  EnrichedHousingRecord,
} from '../ml/californiaData';

interface FeatureEngineeringLabProps {
  includeEngineered: boolean;
  onToggleEngineered: (enabled: boolean) => void;
  championR2: number;
  championRmse: number;
}

function pearsonR(xs: number[], ys: number[]): number {
  const n = xs.length;
  const mx = xs.reduce((a, b) => a + b, 0) / n;
  const my = ys.reduce((a, b) => a + b, 0) / n;
  let num = 0;
  let dx = 0;
  let dy = 0;
  for (let i = 0; i < n; i++) {
    const a = xs[i] - mx;
    const b = ys[i] - my;
    num += a * b;
    dx += a * a;
    dy += b * b;
  }
  return num / (Math.sqrt(dx * dy) || 1);
}

function buildHistogram(values: number[], bins = 12): number[] {
  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = max - min || 1;
  const counts = new Array(bins).fill(0);
  for (const v of values) {
    const idx = Math.min(bins - 1, Math.floor(((v - min) / span) * bins));
    counts[idx]++;
  }
  const peak = Math.max(...counts) || 1;
  return counts.map((c) => Math.round((c / peak) * 100));
}

export function FeatureEngineeringLab({
  includeEngineered,
  onToggleEngineered,
  championR2,
  championRmse,
}: FeatureEngineeringLabProps) {
  const engineeredCards = useMemo(() => {
    const ys = CALIFORNIA_HOUSING_RECORDS.map((r) => r.medianHouseValue);
    return ALL_MODEL_FEATURES.filter((f) => f.category === 'engineered').map((spec) => {
      const vals = CALIFORNIA_HOUSING_RECORDS.map(
        (r) => Number(r[spec.key as keyof EnrichedHousingRecord])
      );
      const meanVal = vals.reduce((a, b) => a + b, 0) / vals.length;
      const minVal = Math.min(...vals);
      const maxVal = Math.max(...vals);
      const corr = pearsonR(vals, ys);
      const histogram = buildHistogram(vals, 14);

      return {
        ...spec,
        meanVal,
        minVal,
        maxVal,
        corr,
        histogram,
      };
    });
  }, []);

  return (
    <section
      id="features"
      className="border-y border-slate-200/80 bg-[#F1F5F9]/65 py-16 lg:py-20"
    >
      <div className="mx-auto max-w-[1440px] px-6 lg:px-10">
        <div className="flex flex-col gap-6 md:flex-row md:items-end md:justify-between border-b border-slate-200 pb-6">
          <div>
            <p className="text-xs font-medium text-[#14B8A6]">
              02. Feature Engineering Lab
            </p>
            <h2 className="mt-1.5 font-display text-2xl sm:text-3xl font-bold tracking-tight text-[#0F172A]">
              Domain-Derived Spatial &amp; Architectural Ratios
            </h2>
            <p className="mt-2 max-w-2xl text-sm text-slate-600">
              Six engineered signals transform raw block-level census aggregates into household-normalized structural and geographic wealth predictors.
            </p>
          </div>

          <div className="glass-panel rounded-xl px-4 py-3 flex flex-wrap items-center gap-4 shrink-0">
            <div className="text-xs">
              <p className="text-slate-500">Active Pipeline Mode</p>
              <p className="font-mono font-semibold text-[#0F172A] tabular-nums">
                R² {(championR2 * 100).toFixed(2)}% · RMSE ${championRmse.toLocaleString('en-US')}
              </p>
            </div>
            <div className="flex items-center gap-1 rounded-lg bg-[#F1F5F9] p-1">
              <button
                type="button"
                onClick={() => onToggleEngineered(true)}
                className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  includeEngineered
                    ? 'bg-[#0F172A] text-white'
                    : 'text-slate-600 hover:text-[#0F172A]'
                }`}
              >
                All 14 Features
              </button>
              <button
                type="button"
                onClick={() => onToggleEngineered(false)}
                className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  !includeEngineered
                    ? 'bg-[#0F172A] text-white'
                    : 'text-slate-600 hover:text-[#0F172A]'
                }`}
              >
                Raw 8 Only
              </button>
            </div>
          </div>
        </div>

        {/* 6 Engineered Feature Cards */}
        <div className="mt-8 grid grid-cols-1 gap-6 md:grid-cols-2 lg:grid-cols-3">
          {engineeredCards.map((feat, idx) => {
            const positiveCorr = feat.corr >= 0;
            return (
              <motion.div
                key={feat.key}
                initial={{ opacity: 0, y: 14 }}
                whileInView={{ opacity: 1, y: 0 }}
                viewport={{ once: true, amount: 0.15 }}
                transition={{ duration: 0.35, delay: idx * 0.04 }}
                className={`glass-panel rounded-2xl p-6 transition-all duration-150 hover:border-slate-300 ${
                  includeEngineered ? 'opacity-100' : 'opacity-60'
                }`}
              >
                <div className="flex items-start justify-between gap-3">
                  <div>
                    <p className="text-xs text-slate-500">
                      0{idx + 1} · {feat.unit}
                    </p>
                    <h3 className="mt-1 font-display text-lg font-bold text-[#0F172A]">
                      {feat.label}
                    </h3>
                  </div>
                  <div className="text-right">
                    <p className="text-[11px] text-slate-500">Target r</p>
                    <p
                      className={`font-mono text-sm font-semibold tabular-nums ${
                        positiveCorr ? 'text-[#0F766E]' : 'text-[#B45309]'
                      }`}
                    >
                      {positiveCorr ? '+' : ''}
                      {feat.corr.toFixed(2)}
                    </p>
                  </div>
                </div>

                <p className="mt-2.5 text-xs leading-relaxed text-slate-600">
                  {feat.description}
                </p>

                {feat.formula && (
                  <div className="mt-3 rounded-lg bg-[#0F172A]/[0.04] px-3 py-2 font-mono text-[11px] text-[#0F172A] truncate" title={feat.formula}>
                    {feat.formula}
                  </div>
                )}

                {/* Distribution Histogram */}
                <div className="mt-5 flex h-14 items-end gap-1" aria-hidden="true">
                  {feat.histogram.map((pct, bIdx) => (
                    <div
                      key={bIdx}
                      className="flex-1 rounded-t-sm transition-all duration-300"
                      style={{
                        height: `${Math.max(8, pct)}%`,
                        backgroundColor: positiveCorr
                          ? bIdx >= 8
                            ? '#14B8A6'
                            : 'rgba(20, 184, 166, 0.38)'
                          : bIdx >= 8
                            ? '#F59E0B'
                            : 'rgba(245, 158, 11, 0.42)',
                      }}
                    />
                  ))}
                </div>

                <div className="mt-3 flex items-center justify-between border-t border-slate-100 pt-3 font-mono text-[11px] text-slate-500 tabular-nums">
                  <span>Min {feat.minVal.toFixed(2)}</span>
                  <span className="font-semibold text-[#0F172A]">
                    Mean {feat.meanVal.toFixed(2)}
                  </span>
                  <span>Max {feat.maxVal.toFixed(2)}</span>
                </div>
              </motion.div>
            );
          })}
        </div>
      </div>
    </section>
  );
}
