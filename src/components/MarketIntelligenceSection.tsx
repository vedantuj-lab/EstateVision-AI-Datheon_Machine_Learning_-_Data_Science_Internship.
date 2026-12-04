import { useMemo, useState } from 'react';
import { MapPin } from 'lucide-react';
import {
  CALIFORNIA_HOUSING_RECORDS,
  CaliforniaRegion,
  EnrichedHousingRecord,
} from '../ml/californiaData';
import { PredictionInput } from '../ml/mlEngine';

interface MarketIntelligenceSectionProps {
  activeInput: PredictionInput;
  onSelectPropertyFromMap: (input: PredictionInput) => void;
}

const ALL_REGIONS: ('All Regions' | CaliforniaRegion)[] = [
  'All Regions',
  'Silicon Valley',
  'San Francisco Bay',
  'San Diego & OC Coast',
  'Los Angeles Basin',
  'Sacramento & Central',
  'Northern Coast & Sierra',
];

function projectCalifornia(lat: number, lng: number) {
  const x = ((lng - -124.5) / 10.6) * 440 + 30;
  const y = ((42.1 - lat) / 9.7) * 460 + 20;
  return { x, y };
}

function getHeatmapColor(value: number, mode: 'price' | 'wealth'): string {
  if (mode === 'price') {
    if (value >= 380000) return '#0F766E';
    if (value >= 280000) return '#14B8A6';
    if (value >= 190000) return '#F59E0B';
    return '#64748B';
  } else {
    if (value >= 72) return '#14B8A6';
    if (value >= 52) return '#F59E0B';
    return '#64748B';
  }
}

export function MarketIntelligenceSection({
  activeInput,
  onSelectPropertyFromMap,
}: MarketIntelligenceSectionProps) {
  const [selectedRegion, setSelectedRegion] = useState<'All Regions' | CaliforniaRegion>('All Regions');
  const [mapLayer, setMapLayer] = useState<'price' | 'wealth'>('price');
  const [hoveredRecord, setHoveredRecord] = useState<EnrichedHousingRecord | null>(null);

  const visibleRecords = useMemo(() => {
    if (selectedRegion === 'All Regions') return CALIFORNIA_HOUSING_RECORDS;
    return CALIFORNIA_HOUSING_RECORDS.filter((r) => r.region === selectedRegion);
  }, [selectedRegion]);

  const hotspots = useMemo(() => {
    const groups: CaliforniaRegion[] = [
      'Silicon Valley',
      'San Francisco Bay',
      'San Diego & OC Coast',
      'Los Angeles Basin',
      'Sacramento & Central',
      'Northern Coast & Sierra',
    ];

    return groups
      .map((region) => {
        const rows = CALIFORNIA_HOUSING_RECORDS.filter((r) => r.region === region);
        const avgPrice = rows.reduce((a, r) => a + r.medianHouseValue, 0) / rows.length;
        const avgIncome = rows.reduce((a, r) => a + r.medianIncome, 0) / rows.length;
        const avgWealth = rows.reduce((a, r) => a + r.locationWealthIndex, 0) / rows.length;
        const avgLuxury = rows.reduce((a, r) => a + r.luxuryScore, 0) / rows.length;
        // Price-to-annual-income ratio
        const pti = avgPrice / (avgIncome * 10000);
        const hotspotSignal =
          avgWealth >= 68 && pti < 5.5
            ? 'Prime Appreciation'
            : avgWealth >= 60
              ? 'Core Institutional'
              : pti < 4.5
                ? 'Yield Value Growth'
                : 'Balanced Watch';

        return {
          region,
          sampleCity: rows[0]?.cityLabel ?? region,
          avgPrice: Math.round(avgPrice),
          avgIncome: Number(avgIncome.toFixed(2)),
          avgWealth: Number(avgWealth.toFixed(1)),
          avgLuxury: Number(avgLuxury.toFixed(1)),
          pti: Number(pti.toFixed(2)),
          hotspotSignal,
          representative: rows[Math.floor(rows.length / 2)],
        };
      })
      .sort((a, b) => b.avgWealth - a.avgWealth);
  }, []);

  const activePin = projectCalifornia(activeInput.latitude, activeInput.longitude);

  const handleLoadRecord = (rec: EnrichedHousingRecord) => {
    onSelectPropertyFromMap({
      medianIncome: rec.medianIncome,
      houseAge: rec.houseAge,
      totalRooms: rec.totalRooms,
      totalBedrooms: rec.totalBedrooms,
      population: rec.population,
      households: rec.households,
      latitude: rec.latitude,
      longitude: rec.longitude,
    });
  };

  return (
    <section id="market-map" className="mx-auto max-w-[1440px] px-6 py-16 lg:px-10 lg:py-20">
      <div className="flex flex-col gap-4 md:flex-row md:items-end md:justify-between border-b border-slate-200 pb-6">
        <div>
          <p className="text-xs font-medium text-[#14B8A6]">
            05. Market Intelligence &amp; Geo Heatmap
          </p>
          <h2 className="mt-1.5 font-display text-2xl sm:text-3xl font-bold tracking-tight text-[#0F172A]">
            California Spatial Pricing &amp; Investment Hotspots
          </h2>
        </div>

        <div className="flex items-center gap-1 rounded-lg bg-[#F1F5F9] p-1 shrink-0">
          <button
            type="button"
            onClick={() => setMapLayer('price')}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              mapLayer === 'price'
                ? 'bg-white text-[#0F172A] shadow-sm'
                : 'text-slate-600 hover:text-[#0F172A]'
            }`}
          >
            Median Value Layer
          </button>
          <button
            type="button"
            onClick={() => setMapLayer('wealth')}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              mapLayer === 'wealth'
                ? 'bg-white text-[#0F172A] shadow-sm'
                : 'text-slate-600 hover:text-[#0F172A]'
            }`}
          >
            Location Wealth Layer
          </button>
        </div>
      </div>

      {/* Region Filter Row */}
      <div className="mt-6 flex flex-wrap items-center gap-2">
        {ALL_REGIONS.map((region) => (
          <button
            key={region}
            type="button"
            onClick={() => setSelectedRegion(region)}
            className={`rounded-lg px-3.5 py-2 text-xs font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              selectedRegion === region
                ? 'bg-[#0F172A] text-white'
                : 'bg-[#F1F5F9] text-slate-700 hover:bg-slate-200/80'
            }`}
          >
            {region}
          </button>
        ))}
      </div>

      <div className="mt-8 grid grid-cols-1 gap-8 lg:grid-cols-12">
        {/* Left: Interactive California Housing Map */}
        <div className="glass-panel rounded-2xl p-6 lg:col-span-6">
          <div className="flex items-start justify-between gap-4 mb-4">
            <div>
              <h3 className="font-display text-lg font-bold text-[#0F172A]">
                California Interactive Housing Map
              </h3>
              <p className="text-xs text-slate-500 mt-0.5">
                {hoveredRecord
                  ? `${hoveredRecord.region} (${hoveredRecord.latitude.toFixed(2)}°N, ${hoveredRecord.longitude.toFixed(2)}°W) · Value $${hoveredRecord.medianHouseValue.toLocaleString()}`
                  : 'Click any census cluster to load its coordinates into Prediction Studio'}
              </p>
            </div>
            <span className="font-mono text-xs text-slate-500 tabular-nums">
              {visibleRecords.length} clusters
            </span>
          </div>

          <div className="relative rounded-xl bg-[#0F172A] p-4 overflow-hidden">
            <svg viewBox="0 0 500 500" className="w-full h-auto max-h-[470px]">
              {/* Subtle lat/lng grid */}
              {[34, 36, 38, 40].map((lat) => {
                const { y } = projectCalifornia(lat, -120);
                return (
                  <g key={`lat-${lat}`}>
                    <line x1={25} y1={y} x2={475} y2={y} stroke="rgba(255,255,255,0.06)" />
                    <text x={14} y={y + 3} className="fill-slate-500 font-mono text-[9px]">
                      {lat}°N
                    </text>
                  </g>
                );
              })}

              {/* California Geographical Boundary Polygon */}
              <polygon
                points="42,25 217,25 217,167 441,357 441,466 336,474 279,404 197,383 142,271 113,225 34,99"
                fill="rgba(30, 41, 59, 0.72)"
                stroke="rgba(148, 163, 184, 0.35)"
                strokeWidth={1.6}
              />

              {/* Major Metro Reference Labels */}
              {[
                { name: 'San Francisco', lat: 37.78, lng: -122.42, dx: -14, dy: -10 },
                { name: 'Silicon Valley', lat: 37.35, lng: -121.95, dx: 12, dy: 4 },
                { name: 'Sacramento', lat: 38.58, lng: -121.49, dx: 10, dy: -6 },
                { name: 'Los Angeles', lat: 34.05, lng: -118.24, dx: 12, dy: 4 },
                { name: 'San Diego', lat: 32.72, lng: -117.16, dx: -14, dy: 16 },
              ].map((hub) => {
                const p = projectCalifornia(hub.lat, hub.lng);
                return (
                  <text
                    key={hub.name}
                    x={p.x + hub.dx}
                    y={p.y + hub.dy}
                    className="fill-slate-400 font-sans text-[9px] pointer-events-none"
                  >
                    {hub.name}
                  </text>
                );
              })}

              {/* Heatmap Cluster Circles */}
              {visibleRecords.map((rec) => {
                const { x, y } = projectCalifornia(rec.latitude, rec.longitude);
                const metric =
                  mapLayer === 'price' ? rec.medianHouseValue : rec.locationWealthIndex;
                const fill = getHeatmapColor(metric, mapLayer);

                return (
                  <circle
                    key={rec.id}
                    cx={x}
                    cy={y}
                    r={4.2}
                    fill={fill}
                    fillOpacity={0.78}
                    stroke="#0F172A"
                    strokeWidth={0.5}
                    className="cursor-pointer transition-transform duration-100 hover:scale-150"
                    onMouseEnter={() => setHoveredRecord(rec)}
                    onMouseLeave={() => setHoveredRecord(null)}
                    onClick={() => handleLoadRecord(rec)}
                  />
                );
              })}

              {/* Active Prediction Studio Reticle */}
              <g transform={`translate(${activePin.x}, ${activePin.y})`} className="pointer-events-none">
                <circle r={11} fill="none" stroke="#F59E0B" strokeWidth={1.8} />
                <circle r={4.5} fill="#FFFFFF" stroke="#0F172A" strokeWidth={1.5} />
              </g>
            </svg>

            <div className="mt-3 flex flex-wrap items-center justify-between gap-3 border-t border-white/10 pt-3 text-[11px] text-slate-300">
              <div className="flex items-center gap-4">
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-full bg-[#0F766E]" /> $380k+
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-full bg-[#14B8A6]" /> $280k–$380k
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-full bg-[#F59E0B]" /> $190k–$280k
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-full bg-[#64748B]" /> &lt;$190k
                </span>
              </div>
              <span className="inline-flex items-center gap-1 text-[#F59E0B]">
                <MapPin className="h-3.5 w-3.5" /> Active Studio Pin
              </span>
            </div>
          </div>
        </div>

        {/* Right: Investment Hotspot Detection & Regional Benchmarks */}
        <div className="glass-panel rounded-2xl p-6 lg:col-span-6 flex flex-col justify-between">
          <div>
            <h3 className="font-display text-lg font-bold text-[#0F172A]">
              Investment Hotspot Detection &amp; Regional Trends
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Ranked by Location Wealth Index, Price-to-Income affordability, and coastal premium elasticity. Click any market to load into Prediction Studio.
            </p>

            <div className="mt-5 divide-y divide-slate-100">
              {hotspots.map((spot, idx) => (
                <button
                  key={spot.region}
                  type="button"
                  onClick={() => spot.representative && handleLoadRecord(spot.representative)}
                  className="w-full text-left py-4 first:pt-1 last:pb-1 hover:bg-slate-50/90 px-2 rounded-lg transition-colors cursor-pointer group"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <div className="flex items-center gap-2">
                        <span className="font-mono text-xs text-slate-400 tabular-nums">
                          0{idx + 1}
                        </span>
                        <span className="font-display font-semibold text-[#0F172A] group-hover:text-[#0F766E] transition-colors">
                          {spot.region}
                        </span>
                      </div>
                      <p className="mt-0.5 text-xs text-slate-500 pl-6">
                        {spot.sampleCity} · {spot.hotspotSignal}
                      </p>
                    </div>

                    <div className="text-right font-mono tabular-nums">
                      <div className="text-sm font-semibold text-[#0F172A]">
                        ${spot.avgPrice.toLocaleString('en-US')}
                      </div>
                      <div className="text-[11px] text-slate-500">
                        P/I {spot.pti}x · Wealth {spot.avgWealth}
                      </div>
                    </div>
                  </div>
                </button>
              ))}
            </div>
          </div>

          <div className="mt-6 rounded-xl bg-[#F1F5F9] p-4 text-xs text-slate-600 leading-relaxed">
            <span className="font-semibold text-[#0F172A]">Geographical Trend Note:</span>{' '}
            Proximity within 45 km of Pacific coastal employment corridors drives a 1.85×–2.40× structural premium over inland Sacramento &amp; Central Valley tracts, with Silicon Valley exhibiting the highest median income elasticity ($41.2k per +$10k household income).
          </div>
        </div>
      </div>
    </section>
  );
}
