import { useMemo, useState } from 'react';
import { motion } from 'motion/react';
import {
  CALIFORNIA_HOUSING_RECORDS,
  CaliforniaRegion,
  DATASET_METADATA,
} from '../ml/californiaData';
import { computeCorrelationMatrix } from '../ml/mlEngine';

const CORE_CORR_KEYS = [
  'medianIncome',
  'houseAge',
  'roomsPerHousehold',
  'bedroomsRatio',
  'populationPerHousehold',
  'luxuryScore',
  'locationWealthIndex',
  'medianHouseValue',
];

const FULL_CORR_KEYS = [
  'medianIncome',
  'houseAge',
  'totalRooms',
  'totalBedrooms',
  'population',
  'households',
  'latitude',
  'longitude',
  'roomsPerHousehold',
  'bedroomsRatio',
  'incomePerRoom',
  'luxuryScore',
  'locationWealthIndex',
  'medianHouseValue',
];

const REGIONS: CaliforniaRegion[] = [
  'Silicon Valley',
  'San Francisco Bay',
  'San Diego & OC Coast',
  'Los Angeles Basin',
  'Northern Coast & Sierra',
  'Sacramento & Central',
];

function correlationCellColor(r: number): string {
  if (r >= 0) {
    const alpha = Math.min(0.92, 0.08 + Math.abs(r) * 0.84);
    return `rgba(20, 184, 166, ${alpha.toFixed(2)})`;
  } else {
    const alpha = Math.min(0.88, 0.08 + Math.abs(r) * 0.8);
    return `rgba(245, 158, 11, ${alpha.toFixed(2)})`;
  }
}

export function DataAnalyticsCenter() {
  const [matrixScope, setMatrixScope] = useState<'core' | 'full'>('core');
  const [hoveredCell, setHoveredCell] = useState<{
    rowLabel: string;
    colLabel: string;
    value: number;
  } | null>(null);

  const corrData = useMemo(() => {
    const keys = matrixScope === 'core' ? CORE_CORR_KEYS : FULL_CORR_KEYS;
    return computeCorrelationMatrix(CALIFORNIA_HOUSING_RECORDS, keys);
  }, [matrixScope]);

  const regionDistributions = useMemo(() => {
    return REGIONS.map((region) => {
      const rows = CALIFORNIA_HOUSING_RECORDS.filter((r) => r.region === region);
      const prices = rows.map((r) => r.medianHouseValue).sort((a, b) => a - b);
      const median = prices[Math.floor(prices.length * 0.5)] ?? 0;
      const p25 = prices[Math.floor(prices.length * 0.25)] ?? 0;
      const p75 = prices[Math.floor(prices.length * 0.75)] ?? 0;
      const avgIncome =
        rows.reduce((acc, r) => acc + r.medianIncome, 0) / Math.max(1, rows.length);
      return {
        region,
        count: rows.length,
        median,
        p25,
        p75,
        avgIncome: Number(avgIncome.toFixed(2)),
      };
    }).sort((a, b) => b.median - a.median);
  }, []);

  const preprocessingAudit = [
    {
      stage: '01. Missing Value Imputation',
      target: 'total_bedrooms (207 nulls / 1.0%)',
      method: 'Regional Median Imputation (435.0)',
      outcome: 'Zero missing fields',
    },
    {
      stage: '02. Outlier Winsorization',
      target: 'roomsPerHousehold, popPerHousehold',
      method: '99.5th Percentile Cap (IQR Guard)',
      outcome: 'Reduced leverage skew',
    },
    {
      stage: '03. Feature Standardization',
      target: 'All continuous predictors',
      method: 'StandardScaler (z = (x - μ) / σ)',
      outcome: 'Train-only fit (no leakage)',
    },
    {
      stage: '04. Stratified Validation Split',
      target: 'California Census Regions (6)',
      method: '80% Train / 20% Holdout Test',
      outcome: 'Balanced regional priors',
    },
  ];

  return (
    <section id="analytics" className="mx-auto max-w-[1440px] px-6 py-16 lg:px-10 lg:py-20">
      <div className="flex flex-col gap-4 md:flex-row md:items-end md:justify-between border-b border-slate-200 pb-6">
        <div>
          <p className="text-xs font-medium text-[#14B8A6]">
            01. Data Analytics Center
          </p>
          <h2 className="mt-1.5 font-display text-2xl sm:text-3xl font-bold tracking-tight text-[#0F172A]">
            California Census Preprocessing &amp; Correlation Structure
          </h2>
        </div>
        <p className="max-w-md text-sm text-slate-600">
          20,640 census block observations audited for completeness, regional variance, and multicollinearity prior to regularization.
        </p>
      </div>

      {/* Dataset Overview Metrics Strip */}
      <div className="mt-8 grid grid-cols-2 gap-4 sm:grid-cols-4">
        <div className="glass-panel rounded-xl p-5">
          <p className="text-xs text-slate-500">Total Records Audited</p>
          <p className="mt-1.5 font-mono text-2xl font-semibold text-[#0F172A] tabular-nums">
            {DATASET_METADATA.fullCensusRows.toLocaleString('en-US')}
          </p>
          <p className="mt-1 text-xs text-slate-500">Pace &amp; Barry CA Census</p>
        </div>

        <div className="glass-panel rounded-xl p-5">
          <p className="text-xs text-slate-500">Missing Values Handled</p>
          <p className="mt-1.5 font-mono text-2xl font-semibold text-[#F59E0B] tabular-nums">
            {DATASET_METADATA.missingValuesDetected}
          </p>
          <p className="mt-1 text-xs text-slate-500">Imputed in {DATASET_METADATA.missingColumn}</p>
        </div>

        <div className="glass-panel rounded-xl p-5">
          <p className="text-xs text-slate-500">Scaling Protocol</p>
          <p className="mt-1.5 font-display text-lg font-bold text-[#0F172A]">
            StandardScaler
          </p>
          <p className="mt-1 text-xs text-slate-500">Zero mean · Unit variance</p>
        </div>

        <div className="glass-panel rounded-xl p-5">
          <p className="text-xs text-slate-500">Validation Topology</p>
          <p className="mt-1.5 font-display text-lg font-bold text-[#14B8A6]">
            80 / 20 Stratified
          </p>
          <p className="mt-1 text-xs text-slate-500">5-Fold GridSearchCV inside Train</p>
        </div>
      </div>

      {/* Main Analytics Grid: Correlation Matrix + Preprocessing + Regional Distribution */}
      <div className="mt-8 grid grid-cols-1 gap-8 lg:grid-cols-12">
        {/* Left: Interactive Correlation Heatmap */}
        <motion.div
          initial={{ opacity: 0, y: 12 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true, amount: 0.2 }}
          transition={{ duration: 0.4 }}
          className="glass-panel rounded-2xl p-6 lg:col-span-7"
        >
          <div className="flex flex-wrap items-center justify-between gap-4 mb-5">
            <div>
              <h3 className="font-display text-lg font-bold text-[#0F172A]">
                Pearson Correlation Matrix
              </h3>
              <p className="text-xs text-slate-500 mt-0.5">
                {hoveredCell
                  ? `${hoveredCell.rowLabel} × ${hoveredCell.colLabel}: r = ${hoveredCell.value.toFixed(2)}`
                  : 'Hover any cell to inspect pairwise correlation strength'}
              </p>
            </div>

            <div className="flex items-center gap-1 rounded-lg bg-[#F1F5F9] p-1">
              <button
                type="button"
                onClick={() => setMatrixScope('core')}
                className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  matrixScope === 'core'
                    ? 'bg-white text-[#0F172A] shadow-sm'
                    : 'text-slate-600 hover:text-[#0F172A]'
                }`}
              >
                Core Signals (8×8)
              </button>
              <button
                type="button"
                onClick={() => setMatrixScope('full')}
                className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  matrixScope === 'full'
                    ? 'bg-white text-[#0F172A] shadow-sm'
                    : 'text-slate-600 hover:text-[#0F172A]'
                }`}
              >
                Full Matrix (14×14)
              </button>
            </div>
          </div>

          <div className="overflow-x-auto pb-2">
            <div
              className="inline-grid gap-1 min-w-full"
              style={{
                gridTemplateColumns: `84px repeat(${corrData.labels.length}, minmax(${matrixScope === 'core' ? '46px' : '34px'}, 1fr))`,
              }}
            >
              {/* Header row */}
              <div />
              {corrData.labels.map((label) => (
                <div
                  key={`col-${label}`}
                  className="text-center font-mono text-[10px] font-medium text-slate-500 pb-1 truncate"
                  title={label}
                >
                  {label}
                </div>
              ))}

              {/* Matrix rows */}
              {corrData.matrix.map((row, rIdx) => (
                <div key={`row-${corrData.keys[rIdx]}`} className="contents">
                  <div
                    className="flex items-center pr-2 font-mono text-[11px] font-medium text-slate-700 truncate"
                    title={corrData.labels[rIdx]}
                  >
                    {corrData.labels[rIdx]}
                  </div>
                  {row.map((val, cIdx) => {
                    const isDarkBg = Math.abs(val) > 0.55;
                    return (
                      <button
                        key={`cell-${rIdx}-${cIdx}`}
                        type="button"
                        onMouseEnter={() =>
                          setHoveredCell({
                            rowLabel: corrData.labels[rIdx],
                            colLabel: corrData.labels[cIdx],
                            value: val,
                          })
                        }
                        onMouseLeave={() => setHoveredCell(null)}
                        style={{ backgroundColor: correlationCellColor(val) }}
                        className={`flex items-center justify-center rounded ${
                          matrixScope === 'core' ? 'h-9 text-[11px]' : 'h-7 text-[9px]'
                        } font-mono tabular-nums transition-transform duration-100 hover:scale-105 cursor-pointer ${
                          isDarkBg ? 'text-white font-semibold' : 'text-[#0F172A]'
                        }`}
                      >
                        {val.toFixed(2)}
                      </button>
                    );
                  })}
                </div>
              ))}
            </div>
          </div>

          <div className="mt-4 flex items-center justify-between text-xs text-slate-500 border-t border-slate-100 pt-3">
            <span>Negative (−1.00 Amber)</span>
            <span>Neutral (0.00)</span>
            <span>Positive (+1.00 Teal)</span>
          </div>
        </motion.div>

        {/* Right Column: Preprocessing Table & Regional Price Distribution */}
        <div className="flex flex-col gap-6 lg:col-span-5">
          {/* Preprocessing Summary */}
          <div className="glass-panel rounded-2xl p-6">
            <h3 className="font-display text-lg font-bold text-[#0F172A]">
              Data Preprocessing Pipeline
            </h3>
            <p className="mt-1 text-xs text-slate-500">
              Deterministic hygiene pipeline applied identically across training and evaluation folds.
            </p>

            <div className="mt-4 overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500">
                    <th className="py-2 pr-3 font-medium">Stage</th>
                    <th className="py-2 pr-3 font-medium">Method</th>
                    <th className="py-2 font-medium text-right">Result</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {preprocessingAudit.map((row) => (
                    <tr key={row.stage} className="hover:bg-slate-50/80 transition-colors">
                      <td className="py-2.5 pr-3 font-medium text-[#0F172A]">
                        <div>{row.stage}</div>
                        <div className="text-[11px] font-normal text-slate-500">{row.target}</div>
                      </td>
                      <td className="py-2.5 pr-3 text-slate-600">{row.method}</td>
                      <td className="py-2.5 text-right font-mono text-[11px] font-medium text-[#0F766E]">
                        {row.outcome}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Regional Price Distribution */}
          <div className="glass-panel rounded-2xl p-6 flex-1">
            <div className="flex items-center justify-between mb-4">
              <div>
                <h3 className="font-display text-lg font-bold text-[#0F172A]">
                  Price Distribution by Region
                </h3>
                <p className="text-xs text-slate-500 mt-0.5">
                  Interquartile range (P25–P75) &amp; median house value
                </p>
              </div>
              <span className="font-mono text-xs text-slate-500">USD ($)</span>
            </div>

            <div className="space-y-4">
              {regionDistributions.map((reg) => {
                const maxScale = 520000;
                const leftPct = (reg.p25 / maxScale) * 100;
                const widthPct = Math.max(4, ((reg.p75 - reg.p25) / maxScale) * 100);
                const medianPct = (reg.median / maxScale) * 100;

                return (
                  <div key={reg.region} className="space-y-1.5">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-medium text-[#0F172A]">{reg.region}</span>
                      <span className="font-mono text-slate-600 tabular-nums">
                        Med ${(reg.median / 1000).toFixed(0)}k · Inc ${reg.avgIncome}0k
                      </span>
                    </div>
                    <div className="relative h-2.5 w-full rounded-full bg-[#F1F5F9]">
                      <div
                        className="absolute top-0 bottom-0 rounded-full bg-[#14B8A6]/35 border border-[#14B8A6]"
                        style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
                      />
                      <div
                        className="absolute -top-0.5 h-3.5 w-1 rounded-full bg-[#0F172A]"
                        style={{ left: `${medianPct}%` }}
                        title={`Median: $${reg.median.toLocaleString('en-US')}`}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
