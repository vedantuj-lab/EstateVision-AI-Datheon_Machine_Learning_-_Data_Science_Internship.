import { useEffect, useState } from 'react';
import { motion } from 'motion/react';
import { ArrowRight, Building2, TrendingUp } from 'lucide-react';
import { PredictionResult, TrainingBundle } from '../ml/mlEngine';
import { DATASET_METADATA } from '../ml/californiaData';

interface HeroSectionProps {
  bundle: TrainingBundle;
  previewPrediction: PredictionResult;
  onNavigate: (sectionId: string) => void;
}

function useAnimatedNumber(target: number, durationMs = 700) {
  const [val, setVal] = useState(target);

  useEffect(() => {
    const startVal = val;
    const diff = target - startVal;
    if (Math.abs(diff) < 1) {
      setVal(target);
      return;
    }
    const startTime = performance.now();
    let frameId = 0;

    const tick = (now: number) => {
      const progress = Math.min(1, (now - startTime) / durationMs);
      const eased = 1 - Math.pow(1 - progress, 3);
      setVal(startVal + diff * eased);
      if (progress < 1) {
        frameId = requestAnimationFrame(tick);
      }
    };

    frameId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frameId);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [target]);

  return val;
}

export function HeroSection({ bundle, previewPrediction, onNavigate }: HeroSectionProps) {
  const [imgError, setImgError] = useState(false);
  const champion = bundle.leaderboard[0];

  const animatedPrice = useAnimatedNumber(previewPrediction.predictedPrice, 650);
  const animatedR2 = useAnimatedNumber(champion.r2 * 100, 650);
  const animatedRmse = useAnimatedNumber(champion.rmse, 650);

  const topDrivers = previewPrediction.waterfall.slice(0, 3);

  return (
    <section id="hero" className="relative overflow-hidden bg-[#0F172A] text-white">
      {/* Background Cityscape with measured scrim */}
      <div className="absolute inset-0">
        {!imgError ? (
          <img
            src="/src/assets/images/hero_california_cityscape_1796352838151.jpg"
            alt="California coastal metropolitan skyline at twilight"
            referrerPolicy="no-referrer"
            onError={() => setImgError(true)}
            className="h-full w-full object-cover object-center opacity-55"
          />
        ) : (
          <div className="h-full w-full bg-gradient-to-br from-[#0F172A] via-slate-900 to-[#134E4A]/40 flex items-center justify-center">
            <Building2 className="h-24 w-24 text-white/10" />
          </div>
        )}
        <div
          aria-hidden="true"
          className="absolute inset-0 bg-gradient-to-r from-[#0F172A]/95 via-[#0F172A]/82 to-[#0F172A]/68"
        />
        <div
          aria-hidden="true"
          className="absolute inset-0 bg-gradient-to-t from-[#0F172A] via-transparent to-[#0F172A]/50"
        />
      </div>

      {/* Hero Split Content */}
      <div className="relative mx-auto max-w-[1440px] px-6 pt-16 pb-14 lg:px-10 lg:pt-20 lg:pb-16">
        <div className="grid grid-cols-1 items-stretch gap-10 lg:grid-cols-12 lg:gap-12">
          {/* Left Narrative Column */}
          <motion.div
            initial={{ opacity: 0, y: 14 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.45, ease: [0.16, 1, 0.3, 1] }}
            className="flex flex-col justify-center lg:col-span-7"
          >
            <p className="text-xs font-medium tracking-wide text-[#14B8A6]">
              California Housing Intelligence · Ridge, Lasso &amp; SHAP Valuation
            </p>

            <h1 className="mt-4 max-w-2xl font-display text-[clamp(2.25rem,4vw,3.65rem)] font-bold leading-[1.08] tracking-tight text-white [text-wrap:balance]">
              Institutional Valuation for California Residential Assets
            </h1>

            <p className="mt-5 max-w-xl text-base leading-relaxed text-slate-300">
              Benchmark regularized regression models, inspect spatial wealth drivers across 20,640 California census blocks, and generate explainable executive appraisals in seconds.
            </p>

            <div className="mt-8 flex flex-wrap items-center gap-4">
              <button
                type="button"
                onClick={() => onNavigate('prediction-studio')}
                className="inline-flex items-center gap-2 rounded-lg bg-[#14B8A6] px-5 py-3 text-sm font-semibold text-[#0F172A] hover:bg-[#2DD4BF] transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#14B8A6]"
              >
                Launch Prediction Studio
                <ArrowRight className="h-4 w-4" />
              </button>

              <button
                type="button"
                onClick={() => onNavigate('model-lab')}
                className="inline-flex items-center gap-2 rounded-lg border border-white/20 bg-white/5 px-5 py-3 text-sm font-semibold text-white hover:bg-white/10 transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer"
              >
                Explore Model Benchmarks
              </button>
            </div>
          </motion.div>

          {/* Right Floating AI Prediction Preview Card */}
          <motion.div
            initial={{ opacity: 0, y: 18 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.5, delay: 0.08, ease: [0.16, 1, 0.3, 1] }}
            className="flex flex-col justify-center lg:col-span-5"
          >
            <div className="glass-panel-dark rounded-2xl p-6 sm:p-7">
              <div className="flex items-start justify-between gap-4 border-b border-white/10 pb-5">
                <div>
                  <p className="text-xs font-medium text-slate-400">
                    Active Appraisal Preview · {previewPrediction.nearestRegion}
                  </p>
                  <p className="mt-2 font-mono text-3xl sm:text-4xl font-semibold tracking-tight text-white tabular-nums">
                    ${Math.round(animatedPrice).toLocaleString('en-US')}
                  </p>
                </div>
                <div className="text-right">
                  <span className="text-xs text-slate-400">Property Grade</span>
                  <p className="mt-1 font-display text-2xl font-bold text-[#F59E0B] tabular-nums">
                    {previewPrediction.propertyGrade}
                  </p>
                </div>
              </div>

              <div className="mt-5 grid grid-cols-3 gap-4 border-b border-white/10 pb-5">
                <div>
                  <p className="text-xs text-slate-400">Confidence</p>
                  <p className="mt-1 font-mono text-lg font-semibold text-[#14B8A6] tabular-nums">
                    {previewPrediction.confidenceScore}%
                  </p>
                </div>
                <div>
                  <p className="text-xs text-slate-400">Investment</p>
                  <p className="mt-1 font-mono text-lg font-semibold text-white tabular-nums">
                    {previewPrediction.investmentPotential}/100
                  </p>
                </div>
                <div>
                  <p className="text-xs text-slate-400">Risk Index</p>
                  <p className="mt-1 font-mono text-lg font-semibold text-slate-200 tabular-nums">
                    {previewPrediction.riskScore}/100
                  </p>
                </div>
              </div>

              <div className="mt-5">
                <div className="flex items-center justify-between text-xs text-slate-400 mb-3">
                  <span>Top SHAP Valuation Contributors</span>
                  <span className="inline-flex items-center gap-1 text-[#14B8A6]">
                    <TrendingUp className="h-3.5 w-3.5" />
                    {champion.shortName} Champion
                  </span>
                </div>
                <div className="space-y-2.5">
                  {topDrivers.map((driver) => {
                    const isPositive = driver.shapImpact >= 0;
                    const barWidth = Math.min(100, Math.max(12, Math.abs(driver.shapImpact) / 1400));
                    return (
                      <div key={driver.key} className="space-y-1">
                        <div className="flex items-center justify-between text-xs">
                          <span className="text-slate-200 font-medium">{driver.label}</span>
                          <span
                            className={`font-mono tabular-nums ${
                              isPositive ? 'text-[#14B8A6]' : 'text-[#F59E0B]'
                            }`}
                          >
                            {isPositive ? '+' : '-'}${Math.abs(driver.shapImpact).toLocaleString('en-US')}
                          </span>
                        </div>
                        <div className="h-1.5 w-full rounded-full bg-white/10 overflow-hidden">
                          <div
                            className={`h-full rounded-full transition-all duration-300 ${
                              isPositive ? 'bg-[#14B8A6]' : 'bg-[#F59E0B]'
                            }`}
                            style={{ width: `${barWidth}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>
          </motion.div>
        </div>

        {/* Full-Width 4-Column Animated KPI Strip Below Hero Split */}
        <div className="mt-12 grid grid-cols-2 gap-6 border-t border-white/15 pt-8 lg:grid-cols-4">
          <div>
            <p className="text-xs font-medium text-slate-400">California Census Blocks</p>
            <p className="mt-1.5 font-mono text-2xl sm:text-3xl font-semibold text-white tabular-nums">
              {DATASET_METADATA.fullCensusRows.toLocaleString('en-US')}
            </p>
            <p className="mt-1 text-xs text-slate-400">
              {DATASET_METADATA.sampleRowsAnalyzed} stratified benchmark clusters
            </p>
          </div>

          <div>
            <p className="text-xs font-medium text-slate-400">Champion R² Accuracy</p>
            <p className="mt-1.5 font-mono text-2xl sm:text-3xl font-semibold text-[#14B8A6] tabular-nums">
              {animatedR2.toFixed(1)}%
            </p>
            <p className="mt-1 text-xs text-slate-400">
              {champion.name} (α = {champion.alpha})
            </p>
          </div>

          <div>
            <p className="text-xs font-medium text-slate-400">Holdout Test RMSE</p>
            <p className="mt-1.5 font-mono text-2xl sm:text-3xl font-semibold text-white tabular-nums">
              ${Math.round(animatedRmse).toLocaleString('en-US')}
            </p>
            <p className="mt-1 text-xs text-slate-400">
              5-fold GridSearchCV validated
            </p>
          </div>

          <div>
            <p className="text-xs font-medium text-slate-400">Model Signal Space</p>
            <p className="mt-1.5 font-mono text-2xl sm:text-3xl font-semibold text-[#F59E0B] tabular-nums">
              {bundle.activeFeatureKeys.length} Features
            </p>
            <p className="mt-1 text-xs text-slate-400">
              8 census inputs · {bundle.activeFeatureKeys.length > 8 ? '6 engineered ratios' : 'raw baseline'}
            </p>
          </div>
        </div>
      </div>
    </section>
  );
}
