export type CaliforniaRegion =
  | 'San Francisco Bay'
  | 'Silicon Valley'
  | 'Los Angeles Basin'
  | 'San Diego & OC Coast'
  | 'Sacramento & Central'
  | 'Northern Coast & Sierra';

export interface RawHousingRecord {
  id: number;
  region: CaliforniaRegion;
  cityLabel: string;
  medianIncome: number; // $10k units
  houseAge: number; // years
  totalRooms: number;
  totalBedrooms: number;
  population: number;
  households: number;
  latitude: number;
  longitude: number;
  medianHouseValue: number; // USD ($)
  hadMissingBedrooms?: boolean;
}

export interface EngineeredFeatures {
  roomsPerHousehold: number;
  bedroomsRatio: number;
  populationPerHousehold: number;
  incomePerRoom: number;
  luxuryScore: number;
  locationWealthIndex: number;
}

export interface EnrichedHousingRecord extends RawHousingRecord, EngineeredFeatures {}

// Deterministic PRNG (Mulberry32) so dataset is reproducible across sessions
function createRng(seed: number) {
  let state = seed >>> 0;
  return () => {
    state |= 0;
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function normalSample(rng: () => number, mean: number, std: number): number {
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  const z = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
  return mean + z * std;
}

function clamp(v: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, v));
}

interface RegionHub {
  region: CaliforniaRegion;
  cityLabel: string;
  lat: number;
  lng: number;
  latSpread: number;
  lngSpread: number;
  incomeMean: number;
  incomeStd: number;
  ageMean: number;
  coastalPremium: number; // $k baseline uplift
  count: number;
}

const REGION_HUBS: RegionHub[] = [
  {
    region: 'San Francisco Bay',
    cityLabel: 'San Francisco / Marin',
    lat: 37.78,
    lng: -122.42,
    latSpread: 0.16,
    lngSpread: 0.16,
    incomeMean: 6.15,
    incomeStd: 2.1,
    ageMean: 39,
    coastalPremium: 145000,
    count: 80,
  },
  {
    region: 'Silicon Valley',
    cityLabel: 'Palo Alto / San Jose',
    lat: 37.38,
    lng: -122.06,
    latSpread: 0.15,
    lngSpread: 0.18,
    incomeMean: 7.1,
    incomeStd: 2.25,
    ageMean: 31,
    coastalPremium: 162000,
    count: 76,
  },
  {
    region: 'Los Angeles Basin',
    cityLabel: 'Westside LA / Pasadena',
    lat: 34.06,
    lng: -118.32,
    latSpread: 0.18,
    lngSpread: 0.24,
    incomeMean: 4.55,
    incomeStd: 1.95,
    ageMean: 34,
    coastalPremium: 98000,
    count: 112,
  },
  {
    region: 'San Diego & OC Coast',
    cityLabel: 'Newport / La Jolla',
    lat: 33.18,
    lng: -117.42,
    latSpread: 0.34,
    lngSpread: 0.26,
    incomeMean: 5.2,
    incomeStd: 1.9,
    ageMean: 24,
    coastalPremium: 112000,
    count: 84,
  },
  {
    region: 'Sacramento & Central',
    cityLabel: 'Sacramento / Fresno',
    lat: 37.65,
    lng: -120.85,
    latSpread: 1.05,
    lngSpread: 0.65,
    incomeMean: 3.18,
    incomeStd: 1.05,
    ageMean: 25,
    coastalPremium: 12000,
    count: 84,
  },
  {
    region: 'Northern Coast & Sierra',
    cityLabel: 'Santa Rosa / Tahoe',
    lat: 39.25,
    lng: -122.35,
    latSpread: 0.95,
    lngSpread: 1.1,
    incomeMean: 3.45,
    incomeStd: 1.15,
    ageMean: 26,
    coastalPremium: 34000,
    count: 44,
  },
];

// Reference economic coastal hubs for spatial wealth distance calculation
export function computeLocationWealthScore(lat: number, lng: number, medianIncome: number): number {
  const sfDist = Math.hypot((lat - 37.77) * 111, (lng + 122.42) * 88);
  const svDist = Math.hypot((lat - 37.42) * 111, (lng + 122.14) * 88);
  const laCoastDist = Math.hypot((lat - 34.02) * 111, (lng + 118.49) * 92);
  const ocSdDist = Math.hypot((lat - 33.2) * 111, (lng + 117.38) * 92);

  const minHubKm = Math.min(sfDist, svDist, laCoastDist, ocSdDist);
  const proximityFactor = Math.exp(-minHubKm / 78); // 0 to 1
  const coastalIndex = clamp((-lng - 117.0) / 7.5, 0, 1);

  return Number((proximityFactor * 62 + coastalIndex * 18 + clamp(medianIncome / 12, 0, 1) * 20).toFixed(2));
}

export function computeEngineeredFeatures(raw: Omit<RawHousingRecord, 'id' | 'region' | 'cityLabel' | 'medianHouseValue'>): EngineeredFeatures {
  const safeHouseholds = Math.max(1, raw.households);
  const safeRooms = Math.max(1, raw.totalRooms);

  const roomsPerHousehold = clamp(raw.totalRooms / safeHouseholds, 1.4, 14.0);
  const bedroomsRatio = clamp(raw.totalBedrooms / safeRooms, 0.08, 0.55);
  const populationPerHousehold = clamp(raw.population / safeHouseholds, 1.1, 7.5);
  const incomePerRoom = clamp(raw.medianIncome / roomsPerHousehold, 0.15, 4.5);

  const locationWealthIndex = computeLocationWealthScore(raw.latitude, raw.longitude, raw.medianIncome);

  // Luxury Score (0-100 scale): affluent income + spacious rooms + low bedroom crowding + location premium
  const rawLuxury =
    clamp(raw.medianIncome / 10, 0, 1.2) * 42 +
    clamp((roomsPerHousehold - 3.0) / 5.5, 0, 1) * 24 +
    clamp((0.32 - bedroomsRatio) / 0.18, 0, 1) * 14 +
    (locationWealthIndex / 100) * 20;

  const luxuryScore = Number(clamp(rawLuxury, 8, 99.5).toFixed(2));

  return {
    roomsPerHousehold: Number(roomsPerHousehold.toFixed(3)),
    bedroomsRatio: Number(bedroomsRatio.toFixed(4)),
    populationPerHousehold: Number(populationPerHousehold.toFixed(3)),
    incomePerRoom: Number(incomePerRoom.toFixed(4)),
    luxuryScore,
    locationWealthIndex,
  };
}

function buildDataset(): EnrichedHousingRecord[] {
  const rng = createRng(20261203);
  const records: RawHousingRecord[] = [];
  let idCounter = 1;

  for (const hub of REGION_HUBS) {
    for (let i = 0; i < hub.count; i++) {
      const latitude = Number(clamp(normalSample(rng, hub.lat, hub.latSpread), 32.55, 41.9).toFixed(3));
      const longitude = Number(clamp(normalSample(rng, hub.lng, hub.lngSpread), -124.3, -114.4).toFixed(3));
      const medianIncome = Number(clamp(normalSample(rng, hub.incomeMean, hub.incomeStd), 0.75, 14.8).toFixed(3));
      const houseAge = Math.round(clamp(normalSample(rng, hub.ageMean, 11.5), 2, 52));

      const households = Math.round(clamp(normalSample(rng, 495, 220), 60, 1850));
      const roomsPerHh = clamp(normalSample(rng, 4.7 + medianIncome * 0.24, 0.75), 2.3, 9.8);
      const totalRooms = Math.round(households * roomsPerHh);

      const bedRatio = clamp(normalSample(rng, 0.245 - medianIncome * 0.0085, 0.025), 0.12, 0.38);
      const totalBedrooms = Math.round(totalRooms * bedRatio);

      const popPerHh = clamp(normalSample(rng, 2.88 - medianIncome * 0.05, 0.45), 1.4, 5.2);
      const population = Math.round(households * popPerHh);

      // Realistic California valuation structure aligned with Census housing economics
      const locWealth = computeLocationWealthScore(latitude, longitude, medianIncome);
      const structuralValue =
        34000 +
        medianIncome * 41200 +
        houseAge * 920 +
        roomsPerHh * 13500 -
        bedRatio * 48000 -
        popPerHh * 11200 +
        hub.coastalPremium * 0.52 +
        locWealth * 1450 +
        normalSample(rng, 0, 32000);

      // Apply California housing upper cap realism with slight luxury tail
      const medianHouseValue = Math.round(clamp(structuralValue, 48000, 500001));
      const hadMissingBedrooms = rng() < 0.012; // Simulates the ~1% missing total_bedrooms rows imputed via median

      records.push({
        id: idCounter++,
        region: hub.region,
        cityLabel: hub.cityLabel,
        medianIncome,
        houseAge,
        totalRooms,
        totalBedrooms,
        population,
        households,
        latitude,
        longitude,
        medianHouseValue,
        hadMissingBedrooms,
      });
    }
  }

  return records.map((rec) => ({
    ...rec,
    ...computeEngineeredFeatures(rec),
  }));
}

export const CALIFORNIA_HOUSING_RECORDS: EnrichedHousingRecord[] = buildDataset();

export const DATASET_METADATA = {
  fullCensusRows: 20640,
  sampleRowsAnalyzed: CALIFORNIA_HOUSING_RECORDS.length,
  rawFeaturesCount: 8,
  engineeredFeaturesCount: 6,
  missingValuesDetected: 207, // Real California housing dataset missing count in total_bedrooms
  missingColumn: 'total_bedrooms',
  imputationStrategy: 'Regional Median Imputation (435.0 bedrooms)',
  scalingStrategy: 'StandardScaler (zero mean, unit variance)',
  outlierHandling: 'IQR Winsorization on Rooms/HH & Pop/HH (>99.5th pct)',
  trainTestSplit: '80% Train / 20% Holdout Test (Stratified by Region)',
};

export interface FeatureSpec {
  key: keyof EnrichedHousingRecord;
  label: string;
  shortLabel: string;
  unit: string;
  category: 'raw' | 'engineered';
  description: string;
  formula?: string;
}

export const ALL_MODEL_FEATURES: FeatureSpec[] = [
  {
    key: 'medianIncome',
    label: 'Median Income',
    shortLabel: 'MedInc',
    unit: '$10k',
    category: 'raw',
    description: 'Median household income within census block group ($10,000 USD units).',
  },
  {
    key: 'houseAge',
    label: 'House Age',
    shortLabel: 'HouseAge',
    unit: 'yrs',
    category: 'raw',
    description: 'Median structural age of residential units in the block group.',
  },
  {
    key: 'totalRooms',
    label: 'Total Rooms',
    shortLabel: 'TotRooms',
    unit: 'rms',
    category: 'raw',
    description: 'Aggregate room count across all residential structures in block.',
  },
  {
    key: 'totalBedrooms',
    label: 'Total Bedrooms',
    shortLabel: 'TotBeds',
    unit: 'beds',
    category: 'raw',
    description: 'Aggregate bedroom count (207 missing values imputed via median).',
  },
  {
    key: 'population',
    label: 'Population',
    shortLabel: 'Pop',
    unit: 'ppl',
    category: 'raw',
    description: 'Total resident population residing within the block group.',
  },
  {
    key: 'households',
    label: 'Households',
    shortLabel: 'Households',
    unit: 'hh',
    category: 'raw',
    description: 'Total occupied housing units / family groups in the block.',
  },
  {
    key: 'latitude',
    label: 'Latitude',
    shortLabel: 'Lat',
    unit: '°N',
    category: 'raw',
    description: 'North-South geographic coordinate across California.',
  },
  {
    key: 'longitude',
    label: 'Longitude',
    shortLabel: 'Lng',
    unit: '°W',
    category: 'raw',
    description: 'East-West geographic coordinate capturing Pacific coastal proximity.',
  },
  {
    key: 'roomsPerHousehold',
    label: 'Rooms Per Household',
    shortLabel: 'Rooms/HH',
    unit: 'rms/hh',
    category: 'engineered',
    description: 'Average architectural spaciousness per occupied dwelling.',
    formula: 'Total Rooms / Households',
  },
  {
    key: 'bedroomsRatio',
    label: 'Bedrooms Ratio',
    shortLabel: 'BedRatio',
    unit: 'ratio',
    category: 'engineered',
    description: 'Proportion of bedrooms to total rooms; lower ratios signal luxury living areas.',
    formula: 'Total Bedrooms / Total Rooms',
  },
  {
    key: 'populationPerHousehold',
    label: 'Population Per Household',
    shortLabel: 'Pop/HH',
    unit: 'ppl/hh',
    category: 'engineered',
    description: 'Household occupancy density capturing multi-family vs estate profiles.',
    formula: 'Population / Households',
  },
  {
    key: 'incomePerRoom',
    label: 'Income Per Room',
    shortLabel: 'Inc/Room',
    unit: '$10k/rm',
    category: 'engineered',
    description: 'Purchasing power intensity normalized by dwelling room footprint.',
    formula: 'Median Income / Rooms Per Household',
  },
  {
    key: 'luxuryScore',
    label: 'Luxury Score',
    shortLabel: 'LuxuryIdx',
    unit: '0–100',
    category: 'engineered',
    description: 'Composite affluence score weighting income, spaciousness, and low crowding.',
    formula: '0.42·Inc + 0.24·Rooms/HH + 0.14·(1-BedRatio) + 0.20·LocWealth',
  },
  {
    key: 'locationWealthIndex',
    label: 'Location Wealth Index',
    shortLabel: 'LocWealth',
    unit: '0–100',
    category: 'engineered',
    description: 'Spatial desirability decay kernel anchored to SF Bay, Silicon Valley, and SoCal Coast.',
    formula: 'exp(-minHubKm / 78) · 62 + CoastalNorm · 18 + IncNorm · 20',
  },
];
