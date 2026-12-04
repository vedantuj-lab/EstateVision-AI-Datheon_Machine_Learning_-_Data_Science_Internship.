import { useState } from 'react';
import { jsPDF } from 'jspdf';
import { Building2, Download, RotateCcw } from 'lucide-react';
import {
  ModelKey,
  PredictionInput,
  PredictionResult,
  TrainingBundle,
} from '../ml/mlEngine';

interface PredictionStudioAndReportProps {
  input: PredictionInput;
  onChangeInput: (next: PredictionInput) => void;
  prediction: PredictionResult;
  bundle: TrainingBundle;
  selectedModel: ModelKey;
  onSelectModel: (key: ModelKey) => void;
}

interface PresetScenario {
  label: string;
  data: PredictionInput;
}

const PRESETS: PresetScenario[] = [
  {
    label: 'Palo Alto Estate',
    data: {
      medianIncome: 9.4,
      houseAge: 28,
      totalRooms: 3450,
      totalBedrooms: 540,
      population: 1220,
      households: 480,
      latitude: 37.44,
      longitude: -122.14,
    },
  },
  {
    label: 'San Francisco Pacific Heights',
    data: {
      medianIncome: 8.1,
      houseAge: 44,
      totalRooms: 2980,
      totalBedrooms: 590,
      population: 1180,
      households: 510,
      latitude: 37.79,
      longitude: -122.43,
    },
  },
  {
    label: 'Santa Monica Coastal',
    data: {
      medianIncome: 7.2,
      houseAge: 33,
      totalRooms: 2640,
      totalBedrooms: 520,
      population: 1140,
      households: 460,
      latitude: 34.02,
      longitude: -118.49,
    },
  },
  {
    label: 'Irvine / OC Master-Planned',
    data: {
      medianIncome: 6.5,
      houseAge: 18,
      totalRooms: 3120,
      totalBedrooms: 595,
      population: 1450,
      households: 495,
      latitude: 33.68,
      longitude: -117.83,
    },
  },
  {
    label: 'Sacramento Suburban',
    data: {
      medianIncome: 3.6,
      houseAge: 22,
      totalRooms: 2420,
      totalBedrooms: 510,
      population: 1380,
      households: 455,
      latitude: 38.58,
      longitude: -121.49,
    },
  },
];

interface FieldSliderProps {
  label: string;
  unit: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (val: number) => void;
}

function FieldSlider({ label, unit, value, min, max, step, onChange }: FieldSliderProps) {
  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between gap-2">
        <label className="text-xs font-medium text-[#0F172A]">{label}</label>
        <div className="flex items-center gap-1.5">
          <input
            type="number"
            value={value}
            min={min}
            max={max}
            step={step}
            onChange={(e) => {
              const parsed = parseFloat(e.target.value);
              if (!Number.isNaN(parsed)) {
                onChange(Math.min(max, Math.max(min, parsed)));
              }
            }}
            className="w-20 rounded-md border border-slate-200 bg-white px-2 py-1 text-right font-mono text-xs text-[#0F172A] tabular-nums focus:border-[#14B8A6] focus:outline-none"
          />
          <span className="w-10 text-[11px] text-slate-500">{unit}</span>
        </div>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        className="ev-slider w-full"
      />
    </div>
  );
}

export function PredictionStudioAndReport({
  input,
  onChangeInput,
  prediction,
  bundle,
  selectedModel,
  onSelectModel,
}: PredictionStudioAndReportProps) {
  const [analystName, setAnalystName] = useState('Institutional Valuation Desk');
  const [propertyTitle, setPropertyTitle] = useState('California Residential Block Asset');
  const [imgError, setImgError] = useState(false);
  const [pdfFeedback, setPdfFeedback] = useState<string | null>(null);

  const activeModel = bundle.models[selectedModel];

  const handleField = (key: keyof PredictionInput, val: number) => {
    const next = { ...input, [key]: val };
    // Keep bedrooms <= totalRooms automatically for physical consistency
    if (key === 'totalRooms' && next.totalBedrooms > val) {
      next.totalBedrooms = Math.round(val * 0.25);
    }
    if (key === 'totalBedrooms' && val > next.totalRooms) {
      next.totalBedrooms = next.totalRooms;
    }
    onChangeInput(next);
  };

  const generateRecommendations = () => {
    const recs: string[] = [];
    if (prediction.investmentPotential >= 75) {
      recs.push(
        'High-conviction coastal/metro growth profile with strong household income support and favorable spatial wealth score.'
      );
    } else if (prediction.investmentPotential >= 55) {
      recs.push(
        'Balanced core residential asset suitable for medium-to-long-term rental yield stability and steady equity compounding.'
      );
    } else {
      recs.push(
        'Value-oriented market segment; prioritize renovation capex efficiency and granular neighborhood micro-location diligence.'
      );
    }

    if (prediction.engineered.bedroomsRatio < 0.21) {
      recs.push(
        'Low bedrooms-to-rooms ratio signals expansive living/entertaining footprints typically commanding luxury resale multiples.'
      );
    } else if (prediction.engineered.bedroomsRatio > 0.27) {
      recs.push(
        'Elevated bedroom density indicates multi-family or high-occupancy rental configuration; underwrite toward gross rent yield.'
      );
    }

    if (prediction.riskScore <= 30) {
      recs.push(
        'Low dispersion between Ridge L2 and Lasso L1 estimates confirms tight valuation consensus and low model extrapolation risk.'
      );
    } else {
      recs.push(
        'Moderate feature dispersion relative to regional census baselines; pair automated appraisal with comparable recent closings.'
      );
    }
    return recs;
  };

  const handleDownloadPDF = () => {
    const doc = new jsPDF({ unit: 'pt', format: 'a4' });
    const pageW = doc.internal.pageSize.getWidth();
    const margin = 44;
    let y = 48;

    // Header Banner
    doc.setFillColor(15, 23, 42); // #0F172A
    doc.rect(0, 0, pageW, 108, 'F');
    doc.setTextColor(20, 184, 166); // #14B8A6
    doc.setFontSize(10);
    doc.text('ESTATEVISION AI  |  EXECUTIVE REAL ESTATE VALUATION REPORT', margin, 36);

    doc.setTextColor(255, 255, 255);
    doc.setFontSize(20);
    doc.text(propertyTitle || 'California Residential Block Asset', margin, 64);

    doc.setTextColor(203, 213, 225);
    doc.setFontSize(9.5);
    doc.text(
      `Prepared by: ${analystName || 'Valuation Desk'}   |   Region: ${prediction.nearestRegion}   |   Generated: ${new Date().toLocaleDateString('en-US')}`,
      margin,
      86
    );

    y = 136;

    // Valuation Summary Box
    doc.setFillColor(241, 245, 249);
    doc.roundedRect(margin, y, pageW - margin * 2, 76, 6, 6, 'F');

    doc.setTextColor(100, 116, 139);
    doc.setFontSize(9);
    doc.text('PREDICTED MARKET VALUATION', margin + 16, y + 22);
    doc.text('CONFIDENCE SCORE', margin + 205, y + 22);
    doc.text('INVESTMENT POTENTIAL', margin + 325, y + 22);
    doc.text('GRADE / RISK', margin + 445, y + 22);

    doc.setTextColor(15, 23, 42);
    doc.setFontSize(20);
    doc.text(`$${prediction.predictedPrice.toLocaleString('en-US')}`, margin + 16, y + 52);

    doc.setTextColor(15, 118, 110);
    doc.setFontSize(15);
    doc.text(`${prediction.confidenceScore}%`, margin + 205, y + 50);

    doc.setTextColor(15, 23, 42);
    doc.text(`${prediction.investmentPotential}/100`, margin + 325, y + 50);
    doc.text(`${prediction.propertyGrade} (${prediction.riskScore})`, margin + 445, y + 50);

    y += 102;

    // Property Inputs & Engineered Features
    doc.setTextColor(15, 23, 42);
    doc.setFontSize(12);
    doc.text('01. Property Inputs & Engineered Ratios', margin, y);
    y += 14;
    doc.setDrawColor(226, 232, 240);
    doc.line(margin, y, pageW - margin, y);
    y += 18;

    const specsLeft = [
      ['Median Income', `$${(input.medianIncome * 10000).toLocaleString('en-US')}/yr`],
      ['House Age', `${input.houseAge} years`],
      ['Total Rooms', `${input.totalRooms.toLocaleString('en-US')}`],
      ['Total Bedrooms', `${input.totalBedrooms.toLocaleString('en-US')}`],
      ['Population', `${input.population.toLocaleString('en-US')}`],
      ['Households', `${input.households.toLocaleString('en-US')}`],
      ['Coordinates', `${input.latitude.toFixed(3)} N, ${input.longitude.toFixed(3)} W`],
    ];

    const specsRight = [
      ['Rooms / Household', `${prediction.engineered.roomsPerHousehold.toFixed(2)}`],
      ['Bedrooms Ratio', `${(prediction.engineered.bedroomsRatio * 100).toFixed(1)}%`],
      ['Pop / Household', `${prediction.engineered.populationPerHousehold.toFixed(2)}`],
      ['Income / Room', `${prediction.engineered.incomePerRoom.toFixed(2)}`],
      ['Luxury Score', `${prediction.engineered.luxuryScore}/100`],
      ['Location Wealth Index', `${prediction.engineered.locationWealthIndex}/100`],
      ['Active ML Engine', `${activeModel.name} (R2 ${(activeModel.r2 * 100).toFixed(1)}%)`],
    ];

    doc.setFontSize(9.5);
    specsLeft.forEach(([k, v], idx) => {
      const rowY = y + idx * 17;
      doc.setTextColor(100, 116, 139);
      doc.text(k, margin, rowY);
      doc.setTextColor(15, 23, 42);
      doc.text(v, margin + 115, rowY);
    });

    specsRight.forEach(([k, v], idx) => {
      const rowY = y + idx * 17;
      doc.setTextColor(100, 116, 139);
      doc.text(k, margin + 265, rowY);
      doc.setTextColor(15, 23, 42);
      doc.text(v, margin + 390, rowY);
    });

    y += 140;

    // SHAP Key Influencing Factors
    doc.setTextColor(15, 23, 42);
    doc.setFontSize(12);
    doc.text('02. Key Influencing SHAP Factors (vs Baseline)', margin, y);
    y += 14;
    doc.line(margin, y, pageW - margin, y);
    y += 18;

    doc.setFontSize(9.5);
    doc.setTextColor(100, 116, 139);
    doc.text(
      `California Baseline E[f(x)]: $${prediction.baseValue.toLocaleString('en-US')}`,
      margin,
      y
    );
    y += 18;

    prediction.waterfall.slice(0, 7).forEach((step) => {
      const sign = step.shapImpact >= 0 ? '+' : '-';
      const absUsd = Math.abs(step.shapImpact).toLocaleString('en-US');
      doc.setTextColor(15, 23, 42);
      doc.text(`${step.label} (${step.featureValueDisplay})`, margin, y);

      if (step.shapImpact >= 0) {
        doc.setTextColor(15, 118, 110);
      } else {
        doc.setTextColor(180, 83, 9);
      }
      doc.text(`${sign}$${absUsd}`, pageW - margin - 70, y);
      y += 16;
    });

    y += 14;

    // Model Consensus & Recommendations
    doc.setTextColor(15, 23, 42);
    doc.setFontSize(12);
    doc.text('03. Cross-Model Consensus & Investment Recommendations', margin, y);
    y += 14;
    doc.line(margin, y, pageW - margin, y);
    y += 18;

    doc.setFontSize(9.5);
    doc.setTextColor(71, 85, 105);
    doc.text(
      `OLS: $${prediction.modelComparison.ols.toLocaleString('en-US')}   |   Ridge L2: $${prediction.modelComparison.ridge.toLocaleString('en-US')}   |   Lasso L1: $${prediction.modelComparison.lasso.toLocaleString('en-US')}`,
      margin,
      y
    );
    y += 22;

    const recs = generateRecommendations();
    recs.forEach((rec, i) => {
      const lines = doc.splitTextToSize(`${i + 1}. ${rec}`, pageW - margin * 2);
      doc.setTextColor(15, 23, 42);
      doc.text(lines, margin, y);
      y += lines.length * 14 + 8;
    });

    // Footer
    doc.setFontSize(8);
    doc.setTextColor(148, 163, 184);
    doc.text(
      'EstateVision AI · California Housing Intelligence Platform · Generated client-side with live regression & SHAP attribution.',
      margin,
      805
    );

    const safeFile = (propertyTitle || 'estatevision_report')
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '_');
    doc.save(`${safeFile}_valuation_report.pdf`);
    setPdfFeedback('Executive PDF downloaded');
    setTimeout(() => setPdfFeedback(null), 3500);
  };

  const recommendations = generateRecommendations();

  return (
    <section
      id="prediction-studio"
      className="border-t border-slate-200/80 bg-[#F1F5F9]/75 py-16 lg:py-20"
    >
      <div className="mx-auto max-w-[1440px] px-6 lg:px-10">
        <div className="flex flex-col gap-4 md:flex-row md:items-end md:justify-between border-b border-slate-200 pb-6">
          <div>
            <p className="text-xs font-medium text-[#14B8A6]">
              06. Prediction Studio &amp; Executive Report Generator
            </p>
            <h2 className="mt-1.5 font-display text-2xl sm:text-3xl font-bold tracking-tight text-[#0F172A]">
              Live Asset Valuation &amp; Institutional PDF Briefing
            </h2>
          </div>

          <div className="flex flex-wrap items-center gap-2 shrink-0">
            <div className="flex items-center gap-1 rounded-lg bg-white p-1 border border-slate-200">
              {(['ridge', 'lasso', 'ols'] as ModelKey[]).map((key) => (
                <button
                  key={key}
                  type="button"
                  onClick={() => onSelectModel(key)}
                  className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    selectedModel === key
                      ? 'bg-[#0F172A] text-white'
                      : 'text-slate-600 hover:text-[#0F172A]'
                  }`}
                >
                  {bundle.models[key].shortName}
                </button>
              ))}
            </div>

            <button
              type="button"
              onClick={() => onChangeInput(PRESETS[0].data)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 cursor-pointer"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Reset
            </button>
          </div>
        </div>

        {/* Preset Scenario Buttons */}
        <div className="mt-6 flex flex-wrap items-center gap-2">
          <span className="text-xs font-medium text-slate-500 mr-1">Market Presets:</span>
          {PRESETS.map((preset) => (
            <button
              key={preset.label}
              type="button"
              onClick={() => {
                onChangeInput(preset.data);
                setPropertyTitle(`${preset.label} Appraisal`);
              }}
              className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-[#0F172A] hover:border-[#14B8A6] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              {preset.label}
            </button>
          ))}
        </div>

        {/* Studio Split Grid */}
        <div className="mt-8 grid grid-cols-1 gap-8 lg:grid-cols-12">
          {/* Left: 8 Census Input Controls + Live Engineered Signals */}
          <div className="glass-panel rounded-2xl p-6 lg:col-span-5">
            <h3 className="font-display text-lg font-bold text-[#0F172A]">
              Property &amp; Census Block Parameters
            </h3>
            <p className="mt-0.5 text-xs text-slate-500">
              Adjust any of the 8 California Housing inputs to recalculate valuation and SHAP attributions in real time.
            </p>

            <div className="mt-6 grid grid-cols-1 gap-5 sm:grid-cols-2">
              <FieldSlider
                label="Median Income"
                unit="$10k"
                value={input.medianIncome}
                min={0.8}
                max={15.0}
                step={0.1}
                onChange={(v) => handleField('medianIncome', v)}
              />
              <FieldSlider
                label="House Age"
                unit="yrs"
                value={input.houseAge}
                min={1}
                max={52}
                step={1}
                onChange={(v) => handleField('houseAge', v)}
              />
              <FieldSlider
                label="Total Rooms"
                unit="rms"
                value={input.totalRooms}
                min={300}
                max={10000}
                step={50}
                onChange={(v) => handleField('totalRooms', v)}
              />
              <FieldSlider
                label="Total Bedrooms"
                unit="beds"
                value={input.totalBedrooms}
                min={60}
                max={2500}
                step={10}
                onChange={(v) => handleField('totalBedrooms', v)}
              />
              <FieldSlider
                label="Population"
                unit="ppl"
                value={input.population}
                min={150}
                max={6000}
                step={25}
                onChange={(v) => handleField('population', v)}
              />
              <FieldSlider
                label="Households"
                unit="hh"
                value={input.households}
                min={50}
                max={2000}
                step={10}
                onChange={(v) => handleField('households', v)}
              />
              <FieldSlider
                label="Latitude"
                unit="°N"
                value={input.latitude}
                min={32.55}
                max={41.95}
                step={0.02}
                onChange={(v) => handleField('latitude', v)}
              />
              <FieldSlider
                label="Longitude"
                unit="°W"
                value={input.longitude}
                min={-124.3}
                max={-114.3}
                step={0.02}
                onChange={(v) => handleField('longitude', v)}
              />
            </div>

            {/* Live Derived Engineered Feature Readout */}
            <div className="mt-7 border-t border-slate-200 pt-5">
              <p className="text-xs font-medium text-slate-500 mb-3">
                Auto-Computed Engineered Signals
              </p>
              <div className="grid grid-cols-3 gap-3 text-xs">
                <div className="rounded-lg bg-[#F1F5F9] p-3">
                  <div className="text-[11px] text-slate-500">Rooms / HH</div>
                  <div className="mt-0.5 font-mono font-semibold text-[#0F172A] tabular-nums">
                    {prediction.engineered.roomsPerHousehold.toFixed(2)}
                  </div>
                </div>
                <div className="rounded-lg bg-[#F1F5F9] p-3">
                  <div className="text-[11px] text-slate-500">Bedrooms Ratio</div>
                  <div className="mt-0.5 font-mono font-semibold text-[#0F172A] tabular-nums">
                    {(prediction.engineered.bedroomsRatio * 100).toFixed(1)}%
                  </div>
                </div>
                <div className="rounded-lg bg-[#F1F5F9] p-3">
                  <div className="text-[11px] text-slate-500">Pop / HH</div>
                  <div className="mt-0.5 font-mono font-semibold text-[#0F172A] tabular-nums">
                    {prediction.engineered.populationPerHousehold.toFixed(2)}
                  </div>
                </div>
                <div className="rounded-lg bg-[#F1F5F9] p-3">
                  <div className="text-[11px] text-slate-500">Income / Room</div>
                  <div className="mt-0.5 font-mono font-semibold text-[#0F172A] tabular-nums">
                    {prediction.engineered.incomePerRoom.toFixed(2)}
                  </div>
                </div>
                <div className="rounded-lg bg-[#F1F5F9] p-3">
                  <div className="text-[11px] text-slate-500">Luxury Score</div>
                  <div className="mt-0.5 font-mono font-semibold text-[#0F766E] tabular-nums">
                    {prediction.engineered.luxuryScore}/100
                  </div>
                </div>
                <div className="rounded-lg bg-[#F1F5F9] p-3">
                  <div className="text-[11px] text-slate-500">Location Wealth</div>
                  <div className="mt-0.5 font-mono font-semibold text-[#0F766E] tabular-nums">
                    {prediction.engineered.locationWealthIndex}/100
                  </div>
                </div>
              </div>
            </div>
          </div>

          {/* Right: Prediction Output Scorecard & Executive PDF Report Generator */}
          <div className="flex flex-col gap-8 lg:col-span-7">
            {/* Valuation Output Card */}
            <div className="rounded-2xl bg-[#0F172A] p-6 sm:p-8 text-white shadow-xl">
              <div className="flex flex-wrap items-start justify-between gap-4 border-b border-white/15 pb-6">
                <div>
                  <p className="text-xs font-medium text-[#14B8A6]">
                    {activeModel.name} · {prediction.nearestRegion}
                  </p>
                  <p className="mt-2 font-mono text-4xl sm:text-5xl font-bold tracking-tight text-white tabular-nums">
                    ${prediction.predictedPrice.toLocaleString('en-US')}
                  </p>
                </div>

                <div className="text-right">
                  <p className="text-xs text-slate-400">Property Grade</p>
                  <p className="mt-1 font-display text-4xl font-bold text-[#F59E0B] tabular-nums">
                    {prediction.propertyGrade}
                  </p>
                </div>
              </div>

              <div className="mt-6 grid grid-cols-2 gap-6 sm:grid-cols-3">
                <div>
                  <p className="text-xs text-slate-400">Confidence Score</p>
                  <p className="mt-1 font-mono text-2xl font-semibold text-[#14B8A6] tabular-nums">
                    {prediction.confidenceScore}%
                  </p>
                  <p className="mt-0.5 text-[11px] text-slate-400">
                    In-distribution stability
                  </p>
                </div>

                <div>
                  <p className="text-xs text-slate-400">Investment Potential</p>
                  <p className="mt-1 font-mono text-2xl font-semibold text-white tabular-nums">
                    {prediction.investmentPotential}/100
                  </p>
                  <p className="mt-0.5 text-[11px] text-[#14B8A6]">
                    {prediction.investmentLabel}
                  </p>
                </div>

                <div>
                  <p className="text-xs text-slate-400">Risk Score</p>
                  <p className="mt-1 font-mono text-2xl font-semibold text-white tabular-nums">
                    {prediction.riskScore}/100
                  </p>
                  <p className="mt-0.5 text-[11px] text-[#F59E0B]">
                    {prediction.riskLabel}
                  </p>
                </div>
              </div>

              {/* Cross-Model Valuation Consensus */}
              <div className="mt-6 grid grid-cols-3 gap-4 border-t border-white/15 pt-5 text-xs">
                <div>
                  <span className="text-slate-400">OLS Baseline</span>
                  <p className="mt-1 font-mono text-sm font-semibold text-slate-200 tabular-nums">
                    ${prediction.modelComparison.ols.toLocaleString('en-US')}
                  </p>
                </div>
                <div>
                  <span className="text-slate-400">Ridge L2 (α={bundle.bestRidgeAlpha})</span>
                  <p className="mt-1 font-mono text-sm font-semibold text-[#14B8A6] tabular-nums">
                    ${prediction.modelComparison.ridge.toLocaleString('en-US')}
                  </p>
                </div>
                <div>
                  <span className="text-slate-400">Lasso L1 (α={bundle.bestLassoAlpha})</span>
                  <p className="mt-1 font-mono text-sm font-semibold text-[#F59E0B] tabular-nums">
                    ${prediction.modelComparison.lasso.toLocaleString('en-US')}
                  </p>
                </div>
              </div>
            </div>

            {/* Executive Report Generator */}
            <div className="glass-panel rounded-2xl p-6 sm:p-7">
              <div className="grid grid-cols-1 gap-6 md:grid-cols-12 items-stretch">
                {/* Architectural Property Visual */}
                <div className="md:col-span-5 overflow-hidden rounded-xl bg-[#0F172A] min-h-[190px]">
                  {!imgError ? (
                    <img
                      src="/src/assets/images/property_coastal_modern_1796352838356.jpg"
                      alt="California modern coastal residential asset"
                      referrerPolicy="no-referrer"
                      onError={() => setImgError(true)}
                      className="h-full w-full object-cover"
                    />
                  ) : (
                    <div className="h-full w-full bg-gradient-to-br from-[#0F172A] to-slate-800 flex items-center justify-center">
                      <Building2 className="h-10 w-10 text-slate-500" />
                    </div>
                  )}
                </div>

                {/* Report Configuration & Download */}
                <div className="md:col-span-7 flex flex-col justify-between">
                  <div>
                    <p className="text-xs font-medium text-[#14B8A6]">
                      Executive Report Generator
                    </p>
                    <h3 className="mt-1 font-display text-xl font-bold text-[#0F172A]">
                      Export Institutional Valuation Dossier
                    </h3>

                    <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2">
                      <div>
                        <label className="block text-[11px] font-medium text-slate-500 mb-1">
                          Report Subject / Asset Title
                        </label>
                        <input
                          type="text"
                          value={propertyTitle}
                          onChange={(e) => setPropertyTitle(e.target.value)}
                          className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-[#0F172A] focus:border-[#14B8A6] focus:outline-none"
                        />
                      </div>
                      <div>
                        <label className="block text-[11px] font-medium text-slate-500 mb-1">
                          Prepared By (Analyst / Desk)
                        </label>
                        <input
                          type="text"
                          value={analystName}
                          onChange={(e) => setAnalystName(e.target.value)}
                          className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-[#0F172A] focus:border-[#14B8A6] focus:outline-none"
                        />
                      </div>
                    </div>

                    <ul className="mt-4 space-y-1.5 text-xs text-slate-600">
                      {recommendations.slice(0, 2).map((rec, i) => (
                        <li key={i} className="leading-relaxed">
                          · {rec}
                        </li>
                      ))}
                    </ul>
                  </div>

                  <div className="mt-5 flex flex-wrap items-center gap-3">
                    <button
                      type="button"
                      onClick={handleDownloadPDF}
                      className="inline-flex items-center gap-2 rounded-lg bg-[#0F172A] px-5 py-2.5 text-xs font-semibold text-white hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                    >
                      <Download className="h-4 w-4 text-[#14B8A6]" />
                      Download Executive PDF Report
                    </button>
                    {pdfFeedback && (
                      <span className="text-xs font-medium text-[#0F766E]">
                        {pdfFeedback}
                      </span>
                    )}
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
