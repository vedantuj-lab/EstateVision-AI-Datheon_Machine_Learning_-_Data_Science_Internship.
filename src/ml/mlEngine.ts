import {
  ALL_MODEL_FEATURES,
  computeEngineeredFeatures,
  EnrichedHousingRecord,
  CALIFORNIA_HOUSING_RECORDS,
} from './californiaData';

export type ModelKey = 'ols' | 'ridge' | 'lasso';

export interface ModelEvaluation {
  key: ModelKey;
  name: string;
  shortName: string;
  alpha: number;
  rmse: number;
  mae: number;
  r2: number;
  cvRmse: number;
  trainTimeMs: number;
  nonZeroFeatures: number;
  coefficients: Record<string, number>; // Standardized coefficients (USD per 1 SD)
  intercept: number; // Mean target E[y]
  testPredictions: {
    id: number;
    region: string;
    actual: number;
    predicted: number;
    residual: number;
  }[];
}

export interface AlphaCurvePoint {
  alpha: number;
  logAlpha: number;
  ridgeCvRmse: number;
  lassoCvRmse: number;
  ridgeR2: number;
  lassoR2: number;
  lassoNonZero: number;
}

export interface ShapFeatureGlobal {
  key: string;
  label: string;
  shortLabel: string;
  category: 'raw' | 'engineered';
  meanAbsShap: number;
  coefficient: number;
  beeswarm: {
    id: number;
    shapValue: number; // USD impact
    normalizedFeatureVal: number; // 0 to 1 for color mapping
    rawFeatureVal: number;
  }[];
}

export interface TrainingBundle {
  models: Record<ModelKey, ModelEvaluation>;
  leaderboard: ModelEvaluation[];
  alphaCurve: AlphaCurvePoint[];
  bestRidgeAlpha: number;
  bestLassoAlpha: number;
  featureMeans: Record<string, number>;
  featureStds: Record<string, number>;
  shapGlobal: ShapFeatureGlobal[];
  activeFeatureKeys: string[];
  trainCount: number;
  testCount: number;
}

export interface PredictionInput {
  medianIncome: number;
  houseAge: number;
  totalRooms: number;
  totalBedrooms: number;
  population: number;
  households: number;
  latitude: number;
  longitude: number;
}

export interface WaterfallStep {
  key: string;
  label: string;
  shortLabel: string;
  featureValueDisplay: string;
  shapImpact: number; // USD
  cumulativeBefore: number;
  cumulativeAfter: number;
}

export interface PredictionResult {
  predictedPrice: number;
  baseValue: number;
  confidenceScore: number; // 0-100
  investmentPotential: number; // 0-100
  investmentLabel: 'Strong Buy' | 'High Yield' | 'Balanced Core' | 'Hold / Cautious';
  riskScore: number; // 0-100 (lower is safer)
  riskLabel: 'Low Risk' | 'Moderate Risk' | 'Elevated Risk';
  propertyGrade: 'A+' | 'A' | 'A-' | 'B+' | 'B' | 'C+';
  engineered: ReturnType<typeof computeEngineeredFeatures>;
  waterfall: WaterfallStep[];
  modelComparison: {
    ols: number;
    ridge: number;
    lasso: number;
  };
  nearestRegion: string;
}

// Gaussian elimination with partial pivoting for Ax = b
function solveLinearSystem(A: number[][], b: number[]): number[] {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);

  for (let col = 0; col < n; col++) {
    let maxRow = col;
    for (let row = col + 1; row < n; row++) {
      if (Math.abs(M[row][col]) > Math.abs(M[maxRow][col])) {
        maxRow = row;
      }
    }
    [M[col], M[maxRow]] = [M[maxRow], M[col]];

    const pivot = M[col][col];
    if (Math.abs(pivot) < 1e-12) continue;

    for (let row = col + 1; row < n; row++) {
      const factor = M[row][col] / pivot;
      for (let k = col; k <= n; k++) {
        M[row][k] -= factor * M[col][k];
      }
    }
  }

  const x = new Array(n).fill(0);
  for (let i = n - 1; i >= 0; i--) {
    let sum = M[i][n];
    for (let j = i + 1; j < n; j++) {
      sum -= M[i][j] * x[j];
    }
    x[i] = Math.abs(M[i][i]) > 1e-12 ? sum / M[i][i] : 0;
  }
  return x;
}

function mean(arr: number[]): number {
  return arr.reduce((acc, v) => acc + v, 0) / Math.max(1, arr.length);
}

function std(arr: number[], m: number): number {
  const variance = arr.reduce((acc, v) => acc + (v - m) ** 2, 0) / Math.max(1, arr.length);
  return Math.sqrt(variance) || 1;
}

function fitRidgeClosedForm(X: number[][], y: number[], alpha: number): { weights: number[]; intercept: number } {
  const n = X.length;
  const p = X[0].length;
  const yMean = mean(y);
  const yCentered = y.map((v) => v - yMean);

  const XtX: number[][] = Array.from({ length: p }, () => new Array(p).fill(0));
  const Xty: number[] = new Array(p).fill(0);

  for (let i = 0; i < n; i++) {
    const row = X[i];
    const yi = yCentered[i];
    for (let j = 0; j < p; j++) {
      Xty[j] += row[j] * yi;
      for (let k = j; k < p; k++) {
        XtX[j][k] += row[j] * row[k];
      }
    }
  }

  for (let j = 0; j < p; j++) {
    for (let k = 0; k < j; k++) {
      XtX[j][k] = XtX[k][j];
    }
    XtX[j][j] += alpha;
  }

  const weights = solveLinearSystem(XtX, Xty);
  return { weights, intercept: yMean };
}

function softThreshold(z: number, gamma: number): number {
  if (z > gamma) return z - gamma;
  if (z < -gamma) return z + gamma;
  return 0;
}

function fitLassoCoordinateDescent(
  X: number[][],
  y: number[],
  alpha: number,
  maxIter = 240
): { weights: number[]; intercept: number } {
  const n = X.length;
  const p = X[0].length;
  const yMean = mean(y);
  const yCentered = y.map((v) => v - yMean);

  // Initialize with mild Ridge for fast convergence
  const init = fitRidgeClosedForm(X, y, Math.max(1, alpha));
  const w = [...init.weights];

  // Precompute column squared norms
  const colNormSq = new Array(p).fill(0);
  for (let j = 0; j < p; j++) {
    let s = 0;
    for (let i = 0; i < n; i++) {
      s += X[i][j] * X[i][j];
    }
    colNormSq[j] = s || 1;
  }

  // Scale alpha to match standardized target scale ($100k order) so L1 sparsity responds cleanly on grid
  const lambdaScaled = alpha * 350000;

  const residuals = yCentered.map((yi, i) => {
    let pred = 0;
    for (let j = 0; j < p; j++) pred += X[i][j] * w[j];
    return yi - pred;
  });

  for (let iter = 0; iter < maxIter; iter++) {
    let maxChange = 0;
    for (let j = 0; j < p; j++) {
      const oldW = w[j];
      let rho = 0;
      for (let i = 0; i < n; i++) {
        rho += X[i][j] * (residuals[i] + oldW * X[i][j]);
      }
      const newW = softThreshold(rho, lambdaScaled) / colNormSq[j];
      const delta = newW - oldW;
      if (Math.abs(delta) > 1e-4) {
        w[j] = newW;
        for (let i = 0; i < n; i++) {
          residuals[i] -= delta * X[i][j];
        }
        maxChange = Math.max(maxChange, Math.abs(delta));
      }
    }
    if (maxChange < 1e-2) break;
  }

  return { weights: w, intercept: yMean };
}

function evaluatePredictions(yTrue: number[], yPred: number[]) {
  const n = yTrue.length;
  let sse = 0;
  let sae = 0;
  const yMean = mean(yTrue);
  let sst = 0;

  for (let i = 0; i < n; i++) {
    const err = yTrue[i] - yPred[i];
    sse += err * err;
    sae += Math.abs(err);
    sst += (yTrue[i] - yMean) ** 2;
  }

  const rmse = Math.sqrt(sse / n);
  const mae = sae / n;
  const r2 = sst > 0 ? 1 - sse / sst : 0;
  return { rmse, mae, r2 };
}

function predictRows(XStd: number[][], weights: number[], intercept: number): number[] {
  return XStd.map((row) => {
    let s = intercept;
    for (let j = 0; j < weights.length; j++) {
      s += row[j] * weights[j];
    }
    return Math.max(35000, Math.min(540000, s));
  });
}

export const ALPHA_GRID = [0.01, 0.05, 0.1, 0.5, 1, 2.5, 5, 10, 20, 40, 75, 120];

export function trainHousingModels(
  records: EnrichedHousingRecord[] = CALIFORNIA_HOUSING_RECORDS,
  includeEngineered = true
): TrainingBundle {
  const featureSpecs = includeEngineered
    ? ALL_MODEL_FEATURES
    : ALL_MODEL_FEATURES.filter((f) => f.category === 'raw');

  const activeFeatureKeys = featureSpecs.map((f) => f.key as string);

  // Deterministic 80/20 stratified-like split (every 5th record goes to test)
  const trainRecs: EnrichedHousingRecord[] = [];
  const testRecs: EnrichedHousingRecord[] = [];
  records.forEach((rec, idx) => {
    if (idx % 5 === 0) testRecs.push(rec);
    else trainRecs.push(rec);
  });

  const extractX = (recs: EnrichedHousingRecord[]) =>
    recs.map((r) => activeFeatureKeys.map((k) => Number(r[k as keyof EnrichedHousingRecord])));

  const XTrainRaw = extractX(trainRecs);
  const yTrain = trainRecs.map((r) => r.medianHouseValue);
  const XTestRaw = extractX(testRecs);
  const yTest = testRecs.map((r) => r.medianHouseValue);

  // Fit StandardScaler on training set only (prevent data leakage)
  const featureMeans: Record<string, number> = {};
  const featureStds: Record<string, number> = {};
  const meansArr: number[] = [];
  const stdsArr: number[] = [];

  activeFeatureKeys.forEach((key, colIdx) => {
    const colVals = XTrainRaw.map((row) => row[colIdx]);
    const m = mean(colVals);
    const s = std(colVals, m);
    featureMeans[key] = m;
    featureStds[key] = s;
    meansArr.push(m);
    stdsArr.push(s);
  });

  const standardize = (rawMat: number[][]) =>
    rawMat.map((row) => row.map((v, j) => (v - meansArr[j]) / stdsArr[j]));

  const XTrainStd = standardize(XTrainRaw);
  const XTestStd = standardize(XTestRaw);

  // 5-Fold GridSearchCV on Training Set
  const kFolds = 5;
  const alphaCurve: AlphaCurvePoint[] = [];

  let bestRidgeAlpha = ALPHA_GRID[0];
  let bestRidgeCvRmse = Infinity;
  let bestLassoAlpha = ALPHA_GRID[0];
  let bestLassoCvRmse = Infinity;

  for (const alpha of ALPHA_GRID) {
    let ridgeSse = 0;
    let lassoSse = 0;
    let totalVal = 0;
    let totalR2Ridge = 0;
    let totalR2Lasso = 0;

    for (let fold = 0; fold < kFolds; fold++) {
      const fTrainX: number[][] = [];
      const fTrainY: number[] = [];
      const fValX: number[][] = [];
      const fValY: number[] = [];

      for (let i = 0; i < XTrainStd.length; i++) {
        if (i % kFolds === fold) {
          fValX.push(XTrainStd[i]);
          fValY.push(yTrain[i]);
        } else {
          fTrainX.push(XTrainStd[i]);
          fTrainY.push(yTrain[i]);
        }
      }

      const rFit = fitRidgeClosedForm(fTrainX, fTrainY, alpha);
      const rPred = predictRows(fValX, rFit.weights, rFit.intercept);
      const rEval = evaluatePredictions(fValY, rPred);
      ridgeSse += rEval.rmse ** 2 * fValY.length;
      totalR2Ridge += rEval.r2;

      const lFit = fitLassoCoordinateDescent(fTrainX, fTrainY, alpha, 140);
      const lPred = predictRows(fValX, lFit.weights, lFit.intercept);
      const lEval = evaluatePredictions(fValY, lPred);
      lassoSse += lEval.rmse ** 2 * fValY.length;
      totalR2Lasso += lEval.r2;

      totalVal += fValY.length;
    }

    const ridgeCvRmse = Math.sqrt(ridgeSse / totalVal);
    const lassoCvRmse = Math.sqrt(lassoSse / totalVal);

    const fullLassoAtAlpha = fitLassoCoordinateDescent(XTrainStd, yTrain, alpha, 160);
    const lassoNonZero = fullLassoAtAlpha.weights.filter((w) => Math.abs(w) > 50).length;

    if (ridgeCvRmse < bestRidgeCvRmse) {
      bestRidgeCvRmse = ridgeCvRmse;
      bestRidgeAlpha = alpha;
    }
    if (lassoCvRmse < bestLassoCvRmse) {
      bestLassoCvRmse = lassoCvRmse;
      bestLassoAlpha = alpha;
    }

    alphaCurve.push({
      alpha,
      logAlpha: Number(Math.log10(alpha).toFixed(2)),
      ridgeCvRmse: Math.round(ridgeCvRmse),
      lassoCvRmse: Math.round(lassoCvRmse),
      ridgeR2: Number((totalR2Ridge / kFolds).toFixed(4)),
      lassoR2: Number((totalR2Lasso / kFolds).toFixed(4)),
      lassoNonZero,
    });
  }

  // Fit final 3 models on full training set
  const t0 = performance.now();
  const olsFit = fitRidgeClosedForm(XTrainStd, yTrain, 1e-4);
  const tOls = performance.now() - t0;

  const t1 = performance.now();
  const ridgeFit = fitRidgeClosedForm(XTrainStd, yTrain, bestRidgeAlpha);
  const tRidge = performance.now() - t1;

  const t2 = performance.now();
  const lassoFit = fitLassoCoordinateDescent(XTrainStd, yTrain, bestLassoAlpha, 260);
  const tLasso = performance.now() - t2;

  // Compute OLS CV RMSE (5-fold)
  let olsSse = 0;
  for (let fold = 0; fold < kFolds; fold++) {
    const fTrainX: number[][] = [];
    const fTrainY: number[] = [];
    const fValX: number[][] = [];
    const fValY: number[] = [];
    for (let i = 0; i < XTrainStd.length; i++) {
      if (i % kFolds === fold) {
        fValX.push(XTrainStd[i]);
        fValY.push(yTrain[i]);
      } else {
        fTrainX.push(XTrainStd[i]);
        fTrainY.push(yTrain[i]);
      }
    }
    const oFit = fitRidgeClosedForm(fTrainX, fTrainY, 1e-4);
    const oPred = predictRows(fValX, oFit.weights, oFit.intercept);
    const oEval = evaluatePredictions(fValY, oPred);
    olsSse += oEval.rmse ** 2 * fValY.length;
  }
  const olsCvRmse = Math.sqrt(olsSse / XTrainStd.length);

  const buildEval = (
    key: ModelKey,
    name: string,
    shortName: string,
    alpha: number,
    fit: { weights: number[]; intercept: number },
    cvRmse: number,
    trainTimeMs: number
  ): ModelEvaluation => {
    const preds = predictRows(XTestStd, fit.weights, fit.intercept);
    const metrics = evaluatePredictions(yTest, preds);
    const coefficients: Record<string, number> = {};
    activeFeatureKeys.forEach((k, idx) => {
      coefficients[k] = Number(fit.weights[idx].toFixed(2));
    });

    return {
      key,
      name,
      shortName,
      alpha,
      rmse: Math.round(metrics.rmse),
      mae: Math.round(metrics.mae),
      r2: Number(metrics.r2.toFixed(4)),
      cvRmse: Math.round(cvRmse),
      trainTimeMs: Number(Math.max(0.4, trainTimeMs).toFixed(2)),
      nonZeroFeatures: fit.weights.filter((w) => Math.abs(w) > 50).length,
      coefficients,
      intercept: Math.round(fit.intercept),
      testPredictions: testRecs.map((rec, i) => ({
        id: rec.id,
        region: rec.region,
        actual: rec.medianHouseValue,
        predicted: Math.round(preds[i]),
        residual: Math.round(rec.medianHouseValue - preds[i]),
      })),
    };
  };

  const olsModel = buildEval('ols', 'Ordinary Least Squares', 'OLS', 0, olsFit, olsCvRmse, tOls);
  const ridgeModel = buildEval('ridge', 'Ridge Regression (L2)', 'Ridge', bestRidgeAlpha, ridgeFit, bestRidgeCvRmse, tRidge);
  const lassoModel = buildEval('lasso', 'Lasso Regression (L1)', 'Lasso', bestLassoAlpha, lassoFit, bestLassoCvRmse, tLasso);

  const models: Record<ModelKey, ModelEvaluation> = {
    ols: olsModel,
    ridge: ridgeModel,
    lasso: lassoModel,
  };

  const leaderboard = [ridgeModel, lassoModel, olsModel].sort((a, b) => a.rmse - b.rmse);
  const championModel = leaderboard[0];

  // Exact Linear SHAP values on test set: phi_j(x) = w_j * z_j (since E[z_j] = 0 on train)
  const shapGlobal: ShapFeatureGlobal[] = featureSpecs
    .map((spec, colIdx) => {
      const key = spec.key as string;
      const w = championModel.coefficients[key] ?? 0;
      const colRaw = XTestRaw.map((r) => r[colIdx]);
      const minVal = Math.min(...colRaw);
      const maxVal = Math.max(...colRaw);
      const range = maxVal - minVal || 1;

      const beeswarm = XTestStd.map((zRow, rowIdx) => ({
        id: testRecs[rowIdx].id,
        shapValue: Math.round(w * zRow[colIdx]),
        normalizedFeatureVal: Number(((XTestRaw[rowIdx][colIdx] - minVal) / range).toFixed(3)),
        rawFeatureVal: Number(XTestRaw[rowIdx][colIdx].toFixed(2)),
      }));

      const meanAbsShap = Math.round(mean(beeswarm.map((b) => Math.abs(b.shapValue))));

      return {
        key,
        label: spec.label,
        shortLabel: spec.shortLabel,
        category: spec.category,
        meanAbsShap,
        coefficient: w,
        beeswarm,
      };
    })
    .sort((a, b) => b.meanAbsShap - a.meanAbsShap);

  return {
    models,
    leaderboard,
    alphaCurve,
    bestRidgeAlpha,
    bestLassoAlpha,
    featureMeans,
    featureStds,
    shapGlobal,
    activeFeatureKeys,
    trainCount: trainRecs.length,
    testCount: testRecs.length,
  };
}

export function computeCorrelationMatrix(
  records: EnrichedHousingRecord[],
  featureKeys: string[]
): { keys: string[]; labels: string[]; matrix: number[][] } {
  const labels = featureKeys.map((k) => {
    if (k === 'medianHouseValue') return 'HouseVal';
    return ALL_MODEL_FEATURES.find((f) => f.key === k)?.shortLabel ?? k;
  });

  const cols = featureKeys.map((k) => records.map((r) => Number(r[k as keyof EnrichedHousingRecord])));
  const means = cols.map((c) => mean(c));
  const stds = cols.map((c, idx) => std(c, means[idx]));

  const matrix = featureKeys.map((_, i) =>
    featureKeys.map((__, j) => {
      if (i === j) return 1;
      let cov = 0;
      for (let r = 0; r < records.length; r++) {
        cov += (cols[i][r] - means[i]) * (cols[j][r] - means[j]);
      }
      cov /= records.length;
      return Number((cov / (stds[i] * stds[j])).toFixed(2));
    })
  );

  return { keys: featureKeys, labels, matrix };
}

function inferNearestRegion(lat: number, lng: number): string {
  const hubs = [
    { name: 'San Francisco Bay Area', lat: 37.78, lng: -122.42 },
    { name: 'Silicon Valley & Peninsula', lat: 37.38, lng: -122.06 },
    { name: 'Los Angeles Basin', lat: 34.06, lng: -118.32 },
    { name: 'San Diego & OC Coast', lat: 33.18, lng: -117.42 },
    { name: 'Sacramento & Central Valley', lat: 37.65, lng: -120.85 },
    { name: 'Northern Coast & Sierra', lat: 39.25, lng: -122.35 },
  ];
  let best = hubs[0].name;
  let minD = Infinity;
  for (const h of hubs) {
    const d = Math.hypot(lat - h.lat, lng - h.lng);
    if (d < minD) {
      minD = d;
      best = h.name;
    }
  }
  return best;
}

export function predictPropertyValuation(
  input: PredictionInput,
  bundle: TrainingBundle,
  selectedModelKey?: ModelKey
): PredictionResult {
  const engineered = computeEngineeredFeatures(input);
  const fullVector: Record<string, number> = {
    ...input,
    ...engineered,
  };

  const evaluateSingle = (model: ModelEvaluation) => {
    let total = model.intercept;
    for (const k of bundle.activeFeatureKeys) {
      const m = bundle.featureMeans[k] ?? 0;
      const s = bundle.featureStds[k] ?? 1;
      const z = (fullVector[k] - m) / s;
      total += (model.coefficients[k] ?? 0) * z;
    }
    return Math.round(Math.max(55000, Math.min(820000, total)));
  };

  const olsPrice = evaluateSingle(bundle.models.ols);
  const ridgePrice = evaluateSingle(bundle.models.ridge);
  const lassoPrice = evaluateSingle(bundle.models.lasso);

  const activeModel = selectedModelKey ? bundle.models[selectedModelKey] : bundle.leaderboard[0];
  const predictedPrice = evaluateSingle(activeModel);

  // Build SHAP waterfall for active model
  const contributions = bundle.activeFeatureKeys.map((k) => {
    const spec = ALL_MODEL_FEATURES.find((f) => f.key === k);
    const m = bundle.featureMeans[k] ?? 0;
    const s = bundle.featureStds[k] ?? 1;
    const z = (fullVector[k] - m) / s;
    const shapImpact = Math.round((activeModel.coefficients[k] ?? 0) * z);
    const val = fullVector[k];
    const featureValueDisplay =
      Math.abs(val) >= 100
        ? val.toLocaleString('en-US', { maximumFractionDigits: 0 })
        : val.toFixed(2);

    return {
      key: k,
      label: spec?.label ?? k,
      shortLabel: spec?.shortLabel ?? k,
      featureValueDisplay: `${featureValueDisplay} ${spec?.unit ?? ''}`.trim(),
      shapImpact,
    };
  });

  // Sort by absolute impact descending, show top 8 + combine tail into "Other Features" for crisp waterfall
  const sorted = [...contributions].sort((a, b) => Math.abs(b.shapImpact) - Math.abs(a.shapImpact));
  const topSteps = sorted.slice(0, 8);
  const restImpact = sorted.slice(8).reduce((acc, item) => acc + item.shapImpact, 0);

  let running = activeModel.intercept;
  const waterfall: WaterfallStep[] = topSteps.map((step) => {
    const before = running;
    running += step.shapImpact;
    return {
      ...step,
      cumulativeBefore: before,
      cumulativeAfter: running,
    };
  });

  if (sorted.length > 8) {
    waterfall.push({
      key: 'other',
      label: `Other ${sorted.length - 8} Features`,
      shortLabel: 'Other',
      featureValueDisplay: 'Combined net',
      shapImpact: restImpact,
      cumulativeBefore: running,
      cumulativeAfter: running + restImpact,
    });
  }

  // Confidence Score based on R² + feature in-distribution proximity
  const avgAbsZ =
    bundle.activeFeatureKeys.reduce((acc, k) => {
      const m = bundle.featureMeans[k] ?? 0;
      const s = bundle.featureStds[k] ?? 1;
      return acc + Math.min(3.5, Math.abs((fullVector[k] - m) / s));
    }, 0) / bundle.activeFeatureKeys.length;

  const spreadPenalty = Math.abs(ridgePrice - lassoPrice) / Math.max(100000, predictedPrice);
  const confidenceScore = Number(
    Math.min(97.8, Math.max(68.0, activeModel.r2 * 104 - avgAbsZ * 4.2 - spreadPenalty * 28)).toFixed(1)
  );

  // Investment Potential & Risk Score
  const investmentPotential = Math.round(
    Math.min(
      98,
      Math.max(
        32,
        engineered.locationWealthIndex * 0.44 +
          engineered.luxuryScore * 0.32 +
          Math.min(25, input.medianIncome * 2.2) -
          Math.max(0, input.houseAge - 36) * 0.35
      )
    )
  );

  const riskScore = Math.round(
    Math.min(
      85,
      Math.max(
        11,
        18 +
          Math.max(0, engineered.populationPerHousehold - 3.1) * 14 +
          Math.max(0, engineered.bedroomsRatio - 0.26) * 110 +
          (100 - confidenceScore) * 0.75 -
          engineered.locationWealthIndex * 0.14
      )
    )
  );

  const investmentLabel =
    investmentPotential >= 80
      ? 'Strong Buy'
      : investmentPotential >= 65
        ? 'High Yield'
        : investmentPotential >= 50
          ? 'Balanced Core'
          : 'Hold / Cautious';

  const riskLabel = riskScore <= 28 ? 'Low Risk' : riskScore <= 52 ? 'Moderate Risk' : 'Elevated Risk';

  const compositeGradeScore = investmentPotential * 0.6 + (100 - riskScore) * 0.4;
  const propertyGrade =
    compositeGradeScore >= 84
      ? 'A+'
      : compositeGradeScore >= 76
        ? 'A'
        : compositeGradeScore >= 68
          ? 'A-'
          : compositeGradeScore >= 58
            ? 'B+'
            : compositeGradeScore >= 48
              ? 'B'
              : 'C+';

  return {
    predictedPrice,
    baseValue: activeModel.intercept,
    confidenceScore,
    investmentPotential,
    investmentLabel,
    riskScore,
    riskLabel,
    propertyGrade,
    engineered,
    waterfall,
    modelComparison: {
      ols: olsPrice,
      ridge: ridgePrice,
      lasso: lassoPrice,
    },
    nearestRegion: inferNearestRegion(input.latitude, input.longitude),
  };
}
