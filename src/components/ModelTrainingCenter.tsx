import { useMemo, useState } from 'react';
import { RefreshCw } from 'lucide-react';
import { ModelKey, TrainingBundle } from '../ml/mlEngine';
import { ALL_MODEL_FEATURES } from '../ml/californiaData';

interface ModelTrainingCenterProps {
  bundle: TrainingBundle;
  selectedModel: ModelKey;
  onSelectModel: (key: ModelKey) => void;
  onRetrainGridSearch: () => void;
  isTraining: boolean;
}

export function ModelTrainingCenter({
  bundle,
  selectedModel,
  onSelectModel,
  onRetrainGridSearch,
  isTraining,
}: ModelTrainingCenterProps) {
  const [hoveredScatter, setHoveredScatter] = useState<{
    region: string;
    actual: number;
    predicted: number;
    residual: number;
  } | null>(null);

  const [hoveredAlpha, setHoveredAlpha] = useState<{
    alpha: number;
    ridgeCvRmse: number;
    lassoCvRmse: number;
  } | null>(null);

  const activeEval = bundle.models[selectedModel];

  // Top 8 features by Ridge vs Lasso absolute standardized coefficient
  const coefComparison = useMemo(() => {
    const ridgeCoefs = bundle.models.ridge.coefficients;
    const lassoCoefs = bundle.models.lasso.coefficients;
    return bundle.activeFeatureKeys
      .map((k) => {
        const label = ALL_MODEL_FEATURES.find((f) => f.key === k)?.shortLabel ?? k;
        return {
          key: k,
          label,
          ridge: ridgeCoefs[k] ?? 0,
          lasso: lassoCoefs[k] ?? 0,
        };
      })
      .sort((a, b) => Math.max(Math.abs(b.ridge), Math.abs(b.lasso)) - Math.max(Math.abs(a.ridge), Math.abs(a.lasso)))
      .slice(0, 8);
  }, [bundle]);

  const maxCoefAbs = useMemo(() => {
    return Math.max(
      1000,
      ...coefComparison.flatMap((c) => [Math.abs(c.ridge), Math.abs(c.lasso)])
    );
  }, [coefComparison]);

  // Alpha optimization SVG scaling
  const alphaChart = useMemo(() => {
    const pts = bundle.alphaCurve;
    const allRmse = pts.flatMap((p) => [p.ridgeCvRmse, p.lassoCvRmse]);
    const minY = Math.min(...allRmse) - 1200;
    const maxY = Math.max(...allRmse) + 1200;
    const minX = pts[0]?.logAlpha ?? -2;
    const maxX = pts[pts.length - 1]?.logAlpha ?? 2;

    const W = 480;
    const H = 220;
    const padL = 52;
    const padR = 18;
    const padT = 18;
    const padB = 34;

    const toX = (logA: number) =>
      padL + ((logA - minX) / Math.max(0.01, maxX - minX)) * (W - padL - padR);
    const toY = (rmse: number) =>
      H - padB - ((rmse - minY) / Math.max(1, maxY - minY)) * (H - padT - padB);

    const ridgePath = pts
      .map((p, i) => `${i === 0 ? 'M' : 'L'} ${toX(p.logAlpha).toFixed(1)} ${toY(p.ridgeCvRmse).toFixed(1)}`)
      .join(' ');
    const lassoPath = pts
      .map((p, i) => `${i === 0 ? 'M' : 'L'} ${toX(p.logAlpha).toFixed(1)} ${toY(p.lassoCvRmse).toFixed(1)}`)
      .join(' ');

    return { pts, W, H, padL, padR, padT, padB, minY, maxY, toX, toY, ridgePath, lassoPath };
  }, [bundle.alphaCurve]);

  return (
    <section id="model-lab" className="mx-auto max-w-[1440px] px-6 py-16 lg:px-10 lg:py-20">
      <div className="flex flex-col gap-5 md:flex-row md:items-end md:justify-between border-b border-slate-200 pb-6">
        <div>
          <p className="text-xs font-medium text-[#14B8A6]">
            03. AI Model Training Center
          </p>
          <h2 className="mt-1.5 font-display text-2xl sm:text-3xl font-bold tracking-tight text-[#0F172A]">
            OLS, Ridge &amp; Lasso Benchmarking with GridSearchCV
          </h2>
          <p className="mt-2 max-w-2xl text-sm text-slate-600">
            5-fold cross-validation evaluates L2 Ridge and L1 Lasso penalty schedules across 12 alpha candidates to prevent overfitting and stabilize multi-collinear housing signals.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3 shrink-0">
          <div className="flex items-center gap-1 rounded-lg bg-[#F1F5F9] p-1">
            {(['ridge', 'lasso', 'ols'] as ModelKey[]).map((key) => (
              <button
                key={key}
                type="button"
                onClick={() => onSelectModel(key)}
                className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  selectedModel === key
                    ? 'bg-white text-[#0F172A] shadow-sm'
                    : 'text-slate-600 hover:text-[#0F172A]'
                }`}
              >
                {bundle.models[key].shortName}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={onRetrainGridSearch}
            disabled={isTraining}
            className="inline-flex items-center gap-2 rounded-lg bg-[#0F172A] px-4 py-2 text-xs font-semibold text-white hover:bg-slate-800 disabled:opacity-60 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${isTraining ? 'animate-spin' : ''}`} />
            {isTraining ? 'Running 5-Fold CV...' : 'Run GridSearchCV'}
          </button>
        </div>
      </div>

      {/* Model Ranking Leaderboard */}
      <div className="mt-8 glass-panel rounded-2xl p-6">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
          <div>
            <h3 className="font-display text-lg font-bold text-[#0F172A]">
              Model Ranking Leaderboard
            </h3>
            <p className="text-xs text-slate-500">
              Train samples: {bundle.trainCount} · Holdout test samples: {bundle.testCount} · Active features: {bundle.activeFeatureKeys.length}
            </p>
          </div>
          <span className="font-mono text-xs text-[#0F766E] font-medium">
            Champion: {bundle.leaderboard[0].name}
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead>
              <tr className="border-b border-slate-200 text-xs text-slate-500">
                <th className="py-3 pr-4 font-medium">Rank &amp; Model</th>
                <th className="py-3 px-3 font-medium text-right">Optimal α</th>
                <th className="py-3 px-3 font-medium text-right">Test RMSE</th>
                <th className="py-3 px-3 font-medium text-right">Test MAE</th>
                <th className="py-3 px-3 font-medium text-right">5-Fold CV RMSE</th>
                <th className="py-3 px-3 font-medium text-right">R² Score</th>
                <th className="py-3 pl-3 font-medium text-right">Active Signals</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {bundle.leaderboard.map((model, idx) => {
                const isSelected = model.key === selectedModel;
                return (
                  <tr
                    key={model.key}
                    onClick={() => onSelectModel(model.key)}
                    className={`cursor-pointer transition-colors ${
                      isSelected ? 'bg-[#14B8A6]/[0.07]' : 'hover:bg-slate-50'
                    }`}
                  >
                    <td className="py-3.5 pr-4">
                      <div className="flex items-center gap-3">
                        <span className="font-mono text-xs font-semibold text-slate-400 tabular-nums">
                          0{idx + 1}
                        </span>
                        <div>
                          <div className="font-display font-semibold text-[#0F172A]">
                            {model.name}
                          </div>
                          <div className="text-xs text-slate-500">
                            {idx === 0 ? 'Lowest generalization error' : model.key === 'lasso' ? 'Sparse L1 feature selection' : 'Unregularized baseline'}
                          </div>
                        </div>
                      </div>
                    </td>
                    <td className="py-3.5 px-3 text-right font-mono text-xs text-slate-700 tabular-nums">
                      {model.alpha === 0 ? '0.00' : model.alpha}
                    </td>
                    <td className="py-3.5 px-3 text-right font-mono font-semibold text-[#0F172A] tabular-nums">
                      ${model.rmse.toLocaleString('en-US')}
                    </td>
                    <td className="py-3.5 px-3 text-right font-mono text-slate-700 tabular-nums">
                      ${model.mae.toLocaleString('en-US')}
                    </td>
                    <td className="py-3.5 px-3 text-right font-mono text-slate-700 tabular-nums">
                      ${model.cvRmse.toLocaleString('en-US')}
                    </td>
                    <td className="py-3.5 px-3 text-right font-mono font-semibold text-[#0F766E] tabular-nums">
                      {(model.r2 * 100).toFixed(2)}%
                    </td>
                    <td className="py-3.5 pl-3 text-right font-mono text-xs text-slate-600 tabular-nums">
                      {model.nonZeroFeatures}/{bundle.activeFeatureKeys.length}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* 4 Required Diagnostic Charts */}
      <div className="mt-8 grid grid-cols-1 gap-8 lg:grid-cols-2">
        {/* Chart 1: Actual vs Predicted */}
        <div className="glass-panel rounded-2xl p-6">
          <div className="flex items-start justify-between gap-4 mb-4">
            <div>
              <h3 className="font-display text-lg font-bold text-[#0F172A]">
                Actual vs Predicted Valuation ({activeEval.shortName})
              </h3>
              <p className="text-xs text-slate-500 mt-0.5">
                {hoveredScatter
                  ? `${hoveredScatter.region}: Actual $${hoveredScatter.actual.toLocaleString()} · Pred $${hoveredScatter.predicted.toLocaleString()}`
                  : 'Holdout test predictions plotted against 45° ideal fit line'}
              </p>
            </div>
            <span className="font-mono text-xs font-semibold text-[#0F766E] tabular-nums">
              R² = {activeEval.r2.toFixed(3)}
            </span>
          </div>

          <svg viewBox="0 0 480 260" className="w-full h-auto overflow-visible">
            {/* Gridlines */}
            {[100000, 200000, 300000, 400000, 500000].map((val) => {
              const y = 225 - ((val - 40000) / 480000) * 200;
              return (
                <g key={val}>
                  <line x1={52} y1={y} x2={460} y2={y} stroke="#E2E8F0" strokeDasharray="3 3" />
                  <text x={44} y={y + 3} textAnchor="end" className="fill-slate-400 font-mono text-[10px]">
                    ${val / 1000}k
                  </text>
                </g>
              );
            })}
            {/* X-axis labels */}
            {[100000, 200000, 300000, 400000, 500000].map((val) => {
              const x = 52 + ((val - 40000) / 480000) * 408;
              return (
                <text key={`x-${val}`} x={x} y={246} textAnchor="middle" className="fill-slate-400 font-mono text-[10px]">
                  ${val / 1000}k
                </text>
              );
            })}

            {/* Ideal diagonal */}
            <line x1={52} y1={225} x2={460} y2={25} stroke="#0F172A" strokeWidth={1.5} strokeDasharray="5 4" />

            {/* Scatter Points */}
            {activeEval.testPredictions.map((pt) => {
              const cx = 52 + ((Math.min(520000, Math.max(40000, pt.actual)) - 40000) / 480000) * 408;
              const cy = 225 - ((Math.min(520000, Math.max(40000, pt.predicted)) - 40000) / 480000) * 200;
              return (
                <circle
                  key={pt.id}
                  cx={cx}
                  cy={cy}
                  r={4.2}
                  fill="#14B8A6"
                  fillOpacity={0.72}
                  stroke="#0F172A"
                  strokeOpacity={0.25}
                  strokeWidth={0.8}
                  className="cursor-pointer transition-transform duration-100 hover:scale-150"
                  onMouseEnter={() => setHoveredScatter(pt)}
                  onMouseLeave={() => setHoveredScatter(null)}
                />
              );
            })}
          </svg>
        </div>

        {/* Chart 2: Residual Analysis */}
        <div className="glass-panel rounded-2xl p-6">
          <div className="flex items-start justify-between gap-4 mb-4">
            <div>
              <h3 className="font-display text-lg font-bold text-[#0F172A]">
                Residual Error Analysis ({activeEval.shortName})
              </h3>
              <p className="text-xs text-slate-500 mt-0.5">
                {hoveredScatter
                  ? `Residual: ${hoveredScatter.residual >= 0 ? '+' : '-'}$${Math.abs(hoveredScatter.residual).toLocaleString()}`
                  : 'Prediction errors (Actual − Predicted) centered around zero'}
              </p>
            </div>
            <span className="font-mono text-xs font-semibold text-slate-700 tabular-nums">
              MAE ${activeEval.mae.toLocaleString('en-US')}
            </span>
          </div>

          <svg viewBox="0 0 480 260" className="w-full h-auto overflow-visible">
            {[-120000, -60000, 0, 60000, 120000].map((res) => {
              const y = 125 - (res / 140000) * 95;
              return (
                <g key={res}>
                  <line
                    x1={56}
                    y1={y}
                    x2={460}
                    y2={y}
                    stroke={res === 0 ? '#0F172A' : '#E2E8F0'}
                    strokeWidth={res === 0 ? 1.4 : 1}
                    strokeDasharray={res === 0 ? undefined : '3 3'}
                  />
                  <text x={48} y={y + 3} textAnchor="end" className="fill-slate-400 font-mono text-[10px]">
                    {res > 0 ? `+${res / 1000}k` : `${res / 1000}k`}
                  </text>
                </g>
              );
            })}

            {[100000, 200000, 300000, 400000, 500000].map((val) => {
              const x = 56 + ((val - 40000) / 480000) * 404;
              return (
                <text key={`rx-${val}`} x={x} y={246} textAnchor="middle" className="fill-slate-400 font-mono text-[10px]">
                  ${val / 1000}k
                </text>
              );
            })}

            {activeEval.testPredictions.map((pt) => {
              const cx = 56 + ((Math.min(520000, Math.max(40000, pt.predicted)) - 40000) / 480000) * 404;
              const clampedRes = Math.max(-135000, Math.min(135000, pt.residual));
              const cy = 125 - (clampedRes / 140000) * 95;
              const isLarge = Math.abs(pt.residual) > 65000;
              return (
                <circle
                  key={`res-${pt.id}`}
                  cx={cx}
                  cy={cy}
                  r={4}
                  fill={isLarge ? '#F59E0B' : '#0F172A'}
                  fillOpacity={isLarge ? 0.85 : 0.55}
                  className="cursor-pointer transition-transform duration-100 hover:scale-150"
                  onMouseEnter={() => setHoveredScatter(pt)}
                  onMouseLeave={() => setHoveredScatter(null)}
                />
              );
            })}
          </svg>
        </div>

        {/* Chart 3: Alpha Optimization Curve (GridSearchCV) */}
        <div className="glass-panel rounded-2xl p-6">
          <div className="flex items-start justify-between gap-4 mb-4">
            <div>
              <h3 className="font-display text-lg font-bold text-[#0F172A]">
                Alpha Optimization Curve (GridSearchCV)
              </h3>
              <p className="text-xs text-slate-500 mt-0.5">
                {hoveredAlpha
                  ? `α = ${hoveredAlpha.alpha}: Ridge CV $${hoveredAlpha.ridgeCvRmse.toLocaleString()} · Lasso CV $${hoveredAlpha.lassoCvRmse.toLocaleString()}`
                  : `5-fold cross-validated RMSE across regularization strength α`}
              </p>
            </div>
            <div className="text-right font-mono text-[11px] text-slate-600 tabular-nums">
              <div>Ridge α* = {bundle.bestRidgeAlpha}</div>
              <div>Lasso α* = {bundle.bestLassoAlpha}</div>
            </div>
          </div>

          <svg viewBox={`0 0 ${alphaChart.W} ${alphaChart.H}`} className="w-full h-auto overflow-visible">
            {[0, 0.33, 0.66, 1].map((frac) => {
              const val = alphaChart.minY + (1 - frac) * (alphaChart.maxY - alphaChart.minY);
              const y = alphaChart.padT + frac * (alphaChart.H - alphaChart.padT - alphaChart.padB);
              return (
                <g key={frac}>
                  <line
                    x1={alphaChart.padL}
                    y1={y}
                    x2={alphaChart.W - alphaChart.padR}
                    y2={y}
                    stroke="#E2E8F0"
                    strokeDasharray="3 3"
                  />
                  <text x={alphaChart.padL - 8} y={y + 3} textAnchor="end" className="fill-slate-400 font-mono text-[10px]">
                    ${(val / 1000).toFixed(1)}k
                  </text>
                </g>
              );
            })}

            <path d={alphaChart.ridgePath} fill="none" stroke="#14B8A6" strokeWidth={2.5} />
            <path d={alphaChart.lassoPath} fill="none" stroke="#F59E0B" strokeWidth={2.5} />

            {alphaChart.pts.map((p) => {
              const cx = alphaChart.toX(p.logAlpha);
              const ry = alphaChart.toY(p.ridgeCvRmse);
              const ly = alphaChart.toY(p.lassoCvRmse);
              const isBestRidge = p.alpha === bundle.bestRidgeAlpha;
              const isBestLasso = p.alpha === bundle.bestLassoAlpha;

              return (
                <g
                  key={p.alpha}
                  onMouseEnter={() =>
                    setHoveredAlpha({
                      alpha: p.alpha,
                      ridgeCvRmse: p.ridgeCvRmse,
                      lassoCvRmse: p.lassoCvRmse,
                    })
                  }
                  onMouseLeave={() => setHoveredAlpha(null)}
                  className="cursor-pointer"
                >
                  <circle
                    cx={cx}
                    cy={ry}
                    r={isBestRidge ? 6 : 3.5}
                    fill={isBestRidge ? '#0F172A' : '#14B8A6'}
                    stroke="#FFFFFF"
                    strokeWidth={1.5}
                  />
                  <circle
                    cx={cx}
                    cy={ly}
                    r={isBestLasso ? 6 : 3.5}
                    fill={isBestLasso ? '#0F172A' : '#F59E0B'}
                    stroke="#FFFFFF"
                    strokeWidth={1.5}
                  />
                  <text x={cx} y={alphaChart.H - 10} textAnchor="middle" className="fill-slate-400 font-mono text-[9px]">
                    {p.alpha}
                  </text>
                </g>
              );
            })}
          </svg>

          <div className="mt-2 flex items-center gap-6 text-xs text-slate-600">
            <span className="inline-flex items-center gap-2">
              <span className="h-2.5 w-2.5 rounded-sm bg-[#14B8A6]" /> Ridge L2 CV RMSE
            </span>
            <span className="inline-flex items-center gap-2">
              <span className="h-2.5 w-2.5 rounded-sm bg-[#F59E0B]" /> Lasso L1 CV RMSE
            </span>
          </div>
        </div>

        {/* Chart 4: Ridge vs Lasso Coefficient Shrinkage Comparison */}
        <div className="glass-panel rounded-2xl p-6">
          <div className="flex items-start justify-between gap-4 mb-4">
            <div>
              <h3 className="font-display text-lg font-bold text-[#0F172A]">
                Ridge vs Lasso Coefficient Shrinkage
              </h3>
              <p className="text-xs text-slate-500 mt-0.5">
                Standardized feature weights (USD change per +1 SD shift)
              </p>
            </div>
            <span className="font-mono text-xs text-slate-500">Top 8 Signals</span>
          </div>

          <div className="space-y-3.5 mt-2">
            {coefComparison.map((item) => {
              const ridgePct = (Math.abs(item.ridge) / maxCoefAbs) * 100;
              const lassoPct = (Math.abs(item.lasso) / maxCoefAbs) * 100;

              return (
                <div key={item.key} className="space-y-1">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-medium text-[#0F172A]">{item.label}</span>
                    <span className="font-mono text-[11px] text-slate-600 tabular-nums">
                      Ridge {item.ridge >= 0 ? '+' : '-'}${Math.abs(Math.round(item.ridge)).toLocaleString()} · Lasso{' '}
                      {Math.abs(item.lasso) < 50
                        ? '$0 (Pruned)'
                        : `${item.lasso >= 0 ? '+' : '-'}$${Math.abs(Math.round(item.lasso)).toLocaleString()}`}
                    </span>
                  </div>
                  <div className="space-y-1">
                    <div className="h-2 w-full rounded-full bg-[#F1F5F9] overflow-hidden">
                      <div
                        className="h-full rounded-full bg-[#14B8A6] transition-all duration-300"
                        style={{ width: `${Math.max(2, ridgePct)}%` }}
                      />
                    </div>
                    <div className="h-2 w-full rounded-full bg-[#F1F5F9] overflow-hidden">
                      <div
                        className="h-full rounded-full bg-[#F59E0B] transition-all duration-300"
                        style={{ width: `${Math.max(1, lassoPct)}%` }}
                      />
                    </div>
                  </div>
                </div>
              );
            })}
          </div>

          <div className="mt-4 flex items-center gap-6 text-xs text-slate-600 border-t border-slate-100 pt-3">
            <span className="inline-flex items-center gap-2">
              <span className="h-2.5 w-2.5 rounded-sm bg-[#14B8A6]" /> Ridge (L2 Weight)
            </span>
            <span className="inline-flex items-center gap-2">
              <span className="h-2.5 w-2.5 rounded-sm bg-[#F59E0B]" /> Lasso (L1 Weight)
            </span>
          </div>
        </div>
      </div>
    </section>
  );
}
