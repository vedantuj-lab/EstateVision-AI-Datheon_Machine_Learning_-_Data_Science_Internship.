import { useMemo, useState } from 'react';
import { TopNav } from './components/TopNav';
import { HeroSection } from './components/HeroSection';
import { DataAnalyticsCenter } from './components/DataAnalyticsCenter';
import { FeatureEngineeringLab } from './components/FeatureEngineeringLab';
import { ModelTrainingCenter } from './components/ModelTrainingCenter';
import { ExplainableAIDashboard } from './components/ExplainableAIDashboard';
import { MarketIntelligenceSection } from './components/MarketIntelligenceSection';
import { PredictionStudioAndReport } from './components/PredictionStudioAndReport';
import {
  ModelKey,
  PredictionInput,
  predictPropertyValuation,
  trainHousingModels,
} from './ml/mlEngine';
import { CALIFORNIA_HOUSING_RECORDS } from './ml/californiaData';

const INITIAL_INPUT: PredictionInput = {
  medianIncome: 8.1,
  houseAge: 34,
  totalRooms: 2980,
  totalBedrooms: 560,
  population: 1180,
  households: 485,
  latitude: 37.78,
  longitude: -122.42,
};

export default function App() {
  const [includeEngineered, setIncludeEngineered] = useState(true);
  const [selectedModel, setSelectedModel] = useState<ModelKey>('ridge');
  const [isTraining, setIsTraining] = useState(false);
  const [retrainNonce, setRetrainNonce] = useState(0);
  const [studioInput, setStudioInput] = useState<PredictionInput>(INITIAL_INPUT);

  const bundle = useMemo(() => {
    void retrainNonce;
    return trainHousingModels(CALIFORNIA_HOUSING_RECORDS, includeEngineered);
  }, [includeEngineered, retrainNonce]);

  const activePrediction = useMemo(() => {
    return predictPropertyValuation(studioInput, bundle, selectedModel);
  }, [studioInput, bundle, selectedModel]);

  const handleNavigate = (sectionId: string) => {
    const el = document.getElementById(sectionId);
    if (el) {
      el.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  };

  const handleRetrainGridSearch = () => {
    setIsTraining(true);
    setTimeout(() => {
      setRetrainNonce((n) => n + 1);
      setIsTraining(false);
    }, 380);
  };

  const handleSelectFromMap = (nextInput: PredictionInput) => {
    setStudioInput(nextInput);
    handleNavigate('prediction-studio');
  };

  const champion = bundle.leaderboard[0];

  return (
    <div className="min-h-screen bg-[#FAFAF8] text-[#0F172A]">
      <TopNav onNavigate={handleNavigate} />

      <main>
        <HeroSection
          bundle={bundle}
          previewPrediction={activePrediction}
          onNavigate={handleNavigate}
        />

        <DataAnalyticsCenter />

        <FeatureEngineeringLab
          includeEngineered={includeEngineered}
          onToggleEngineered={setIncludeEngineered}
          championR2={champion.r2}
          championRmse={champion.rmse}
        />

        <ModelTrainingCenter
          bundle={bundle}
          selectedModel={selectedModel}
          onSelectModel={setSelectedModel}
          onRetrainGridSearch={handleRetrainGridSearch}
          isTraining={isTraining}
        />

        <ExplainableAIDashboard
          bundle={bundle}
          prediction={activePrediction}
        />

        <MarketIntelligenceSection
          activeInput={studioInput}
          onSelectPropertyFromMap={handleSelectFromMap}
        />

        <PredictionStudioAndReport
          input={studioInput}
          onChangeInput={setStudioInput}
          prediction={activePrediction}
          bundle={bundle}
          selectedModel={selectedModel}
          onSelectModel={setSelectedModel}
        />
      </main>

      <footer className="border-t border-slate-200 bg-[#0F172A] text-slate-400">
        <div className="mx-auto flex max-w-[1440px] flex-col gap-4 px-6 py-8 sm:flex-row sm:items-center sm:justify-between lg:px-10">
          <div>
            <p className="font-display text-sm font-semibold text-white">
              EstateVision AI
            </p>
            <p className="mt-1 text-xs text-slate-400">
              California Housing Intelligence · OLS, Ridge, Lasso &amp; SHAP Valuation Suite
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-6 text-xs">
            <button
              type="button"
              onClick={() => handleNavigate('analytics')}
              className="hover:text-white transition-colors cursor-pointer"
            >
              Analytics
            </button>
            <button
              type="button"
              onClick={() => handleNavigate('features')}
              className="hover:text-white transition-colors cursor-pointer"
            >
              Feature Lab
            </button>
            <button
              type="button"
              onClick={() => handleNavigate('model-lab')}
              className="hover:text-white transition-colors cursor-pointer"
            >
              Model Lab
            </button>
            <button
              type="button"
              onClick={() => handleNavigate('prediction-studio')}
              className="hover:text-white transition-colors cursor-pointer"
            >
              Prediction Studio
            </button>
          </div>
        </div>
      </footer>
    </div>
  );
}
