import { useMemo, useState } from 'react';
import { PredictionResult, TrainingBundle } from '../ml/mlEngine';

interface ExplainableAIDashboardProps {
  bundle: TrainingBundle;
  prediction: PredictionResult;
}

export function ExplainableAIDashboard({ bundle, prediction }: ExplainableAIDashboardProps) {
  const [hoveredShapPoint, setHoveredShapPoint] = useState<{
    feature: string;
    shapValue: number;
    rawVal: number;
  } | null>(null);

  const topFeatures = useMemo(() => bundle.shapGlobal.slice(0, 10), [bundle.shapGlobal]);
  const maxMeanShap = Math.max(1000, ...topFeatures.map((f) => f.meanAbsShap));
  const maxBeeswarmAbs = useMemo(() => {
    const all = topFeatures.flatMap((f) => f.beeswarm.map((b) => Math.abs(b.shapValue)));
    return Math.max(25000, ...all);
  }, [topFeatures]);

  // Waterfall domain bounds
  const waterfallBounds = useMemo(() => {
    const points = [
      prediction.baseValue,
      ...prediction.waterfall.map((w) => w.cumulativeAfter),
    ];
    const min = Math.min(...points) - 25000;
    const max = Math.max(...points) + 25000;
    return { min, max, span: Math.max(10000, max - min) };
  }, [prediction]);

  return (
    <section
      id="explainability"
      className="border-y border-slate-200/80 bg-[#F1F5F9]/65 py-16 lg:py-20"
    >
      <div className="mx-auto max-w-[1440px] px-6 lg:px-10">
        <div className="flex flex-col gap-4 md:flex-row md:items-end md:justify-between border-b border-slate-200 pb-6">
          <div>
            <p className="text-xs font-medium text-[#14B8A6]">
              04. Explainable AI Dashboard
            </p>
            <h2 className="mt-1.5 font-display text-2xl sm:text-3xl font-bold tracking-tight text-[#0F172A]">
              SHAP Global Attribution &amp; Local Prediction Waterfall
            </h2>
          </div>
          <p className="max-w-md text-sm text-slate-600">
            Exact additive Shapley decompositions attribute every dollar above or below the California baseline (${prediction.baseValue.toLocaleString('en-US')}) to individual property drivers.
          </p>
        </div>

        <div className="mt-8 grid grid-cols-1 gap-8 lg:grid-cols-12">
          {/* Left: Global Mean |SHAP| Importance + Beeswarm Summary */}
          <div className="glass-panel rounded-2xl p-6 lg:col-span-6">
            <div className="flex items-start justify-between gap-4 mb-5">
              <div>
                <h3 className="font-display text-lg font-bold text-[#0F172A]">
                  SHAP Summary &amp; Feature Importance
                </h3>
                <p className="text-xs text-slate-500 mt-0.5">
                  {hoveredShapPoint
                    ? `${hoveredShapPoint.feature} = ${hoveredShapPoint.rawVal} → SHAP ${
                        hoveredShapPoint.shapValue >= 0 ? '+' : '-'
                      }$${Math.abs(hoveredShapPoint.shapValue).toLocaleString()}`
                    : 'Mean |SHAP| magnitude (left) and test-set impact dispersion (right)'}
                </p>
              </div>
              <span className="font-mono text-xs text-slate-500">Top 10</span>
            </div>

            <div className="space-y-3.5">
              {topFeatures.map((feat) => {
                const importancePct = (feat.meanAbsShap / maxMeanShap) * 100;
                // Sample up to 38 dots evenly for clean beeswarm readability
                const sampleDots = feat.beeswarm.filter((_, idx) => idx % 2 === 0).slice(0, 38);

                return (
                  <div
                    key={feat.key}
                    className="grid grid-cols-12 items-center gap-3 py-1"
                  >
                    <div className="col-span-4">
                      <div className="text-xs font-medium text-[#0F172A] truncate" title={feat.label}>
                        {feat.label}
                      </div>
                      <div className="font-mono text-[10px] text-slate-500 tabular-nums">
                        |SHAP| ${(feat.meanAbsShap / 1000).toFixed(1)}k
                      </div>
                    </div>

                    {/* Mean |SHAP| Bar */}
                    <div className="col-span-3">
                      <div className="h-2.5 w-full rounded-full bg-slate-200/80 overflow-hidden">
                        <div
                          className={`h-full rounded-full ${
                            feat.category === 'engineered' ? 'bg-[#14B8A6]' : 'bg-[#0F172A]'
                          }`}
                          style={{ width: `${Math.max(4, importancePct)}%` }}
                        />
                      </div>
                    </div>

                    {/* Beeswarm Distribution Track */}
                    <div className="col-span-5 relative h-6 flex items-center">
                      <div className="absolute left-1/2 top-0 bottom-0 w-px bg-slate-300" />
                      {sampleDots.map((dot, dIdx) => {
                        const xOffset = 50 + (dot.shapValue / maxBeeswarmAbs) * 46;
                        const clampedLeft = Math.min(96, Math.max(4, xOffset));
                        // Deterministic vertical jitter
                        const yOffset = ((dIdx * 37) % 13) - 6;
                        const isHighVal = dot.normalizedFeatureVal >= 0.5;
                        return (
                          <button
                            key={dot.id}
                            type="button"
                            aria-label={`${feat.label} sample`}
                            onMouseEnter={() =>
                              setHoveredShapPoint({
                                feature: feat.label,
                                shapValue: dot.shapValue,
                                rawVal: dot.rawFeatureVal,
                              })
                            }
                            onMouseLeave={() => setHoveredShapPoint(null)}
                            className="absolute h-2 w-2 -translate-x-1/2 rounded-full transition-transform duration-100 hover:scale-150 cursor-pointer"
                            style={{
                              left: `${clampedLeft}%`,
                              transform: `translate(-50%, ${yOffset}px)`,
                              backgroundColor: isHighVal ? '#14B8A6' : '#F59E0B',
                              opacity: 0.78,
                            }}
                          />
                        );
                      })}
                    </div>
                  </div>
                );
              })}
            </div>

            <div className="mt-5 flex flex-wrap items-center justify-between gap-3 border-t border-slate-100 pt-3 text-xs text-slate-600">
              <div className="flex items-center gap-4">
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-full bg-[#14B8A6]" /> High Feature Value
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-full bg-[#F59E0B]" /> Low Feature Value
                </span>
              </div>
              <span className="font-mono text-[11px] text-slate-500">
                −${Math.round(maxBeeswarmAbs / 1000)}k to +${Math.round(maxBeeswarmAbs / 1000)}k
              </span>
            </div>
          </div>

          {/* Right: Prediction Contribution Waterfall Chart */}
          <div className="glass-panel rounded-2xl p-6 lg:col-span-6">
            <div className="flex flex-wrap items-start justify-between gap-4 mb-5">
              <div>
                <h3 className="font-display text-lg font-bold text-[#0F172A]">
                  Prediction Contribution Waterfall
                </h3>
                <p className="text-xs text-slate-500 mt-0.5">
                  Live decomposition for active Prediction Studio property ({prediction.nearestRegion})
                </p>
              </div>
              <div className="text-right">
                <span className="text-[11px] text-slate-500">Final Appraisal</span>
                <p className="font-mono text-base font-bold text-[#0F172A] tabular-nums">
                  ${prediction.predictedPrice.toLocaleString('en-US')}
                </p>
              </div>
            </div>

            <div className="space-y-3">
              {/* Base Value E[f(x)] */}
              <div className="grid grid-cols-12 items-center gap-3 pb-2 border-b border-slate-100">
                <div className="col-span-4 text-xs font-medium text-slate-600">
                  E[f(x)] Baseline
                </div>
                <div className="col-span-6 relative h-5 flex items-center">
                  <div
                    className="h-3 rounded bg-slate-300"
                    style={{
                      width: `${Math.max(
                        6,
                        ((prediction.baseValue - waterfallBounds.min) / waterfallBounds.span) * 100
                      )}%`,
                    }}
                  />
                </div>
                <div className="col-span-2 text-right font-mono text-xs text-slate-700 tabular-nums">
                  ${(prediction.baseValue / 1000).toFixed(0)}k
                </div>
              </div>

              {/* Waterfall Steps */}
              {prediction.waterfall.map((step) => {
                const startVal = Math.min(step.cumulativeBefore, step.cumulativeAfter);
                const endVal = Math.max(step.cumulativeBefore, step.cumulativeAfter);
                const leftPct = ((startVal - waterfallBounds.min) / waterfallBounds.span) * 100;
                const widthPct = Math.max(2.5, ((endVal - startVal) / waterfallBounds.span) * 100);
                const isPos = step.shapImpact >= 0;

                return (
                  <div key={step.key} className="grid grid-cols-12 items-center gap-3">
                    <div className="col-span-4">
                      <div className="text-xs font-medium text-[#0F172A] truncate" title={step.label}>
                        {step.shortLabel}
                      </div>
                      <div className="font-mono text-[10px] text-slate-500 truncate">
                        {step.featureValueDisplay}
                      </div>
                    </div>

                    <div className="col-span-6 relative h-5 flex items-center bg-slate-100/70 rounded">
                      <div
                        className={`absolute h-3.5 rounded transition-all duration-300 ${
                          isPos ? 'bg-[#14B8A6]' : 'bg-[#F59E0B]'
                        }`}
                        style={{
                          left: `${Math.max(0, Math.min(96, leftPct))}%`,
                          width: `${Math.min(100 - Math.max(0, leftPct), widthPct)}%`,
                        }}
                      />
                    </div>

                    <div
                      className={`col-span-2 text-right font-mono text-xs font-semibold tabular-nums ${
                        isPos ? 'text-[#0F766E]' : 'text-[#B45309]'
                      }`}
                    >
                      {isPos ? '+' : '-'}${(Math.abs(step.shapImpact) / 1000).toFixed(1)}k
                    </div>
                  </div>
                );
              })}

              {/* Final Output Bar */}
              <div className="grid grid-cols-12 items-center gap-3 pt-2 border-t border-slate-200">
                <div className="col-span-4 text-xs font-bold text-[#0F172A]">
                  f(x) Predicted Price
                </div>
                <div className="col-span-6 relative h-5 flex items-center">
                  <div
                    className="h-3.5 rounded bg-[#0F172A] transition-all duration-300"
                    style={{
                      width: `${Math.max(
                        8,
                        Math.min(
                          100,
                          ((prediction.predictedPrice - waterfallBounds.min) / waterfallBounds.span) * 100
                        )
                      )}%`,
                    }}
                  />
                </div>
                <div className="col-span-2 text-right font-mono text-xs font-bold text-[#0F172A] tabular-nums">
                  ${(prediction.predictedPrice / 1000).toFixed(0)}k
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
