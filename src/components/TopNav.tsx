import { useState } from 'react';
import { Menu, X } from 'lucide-react';

interface TopNavProps {
  onNavigate: (sectionId: string) => void;
}

const NAV_ITEMS = [
  { id: 'analytics', label: 'Analytics' },
  { id: 'features', label: 'Features' },
  { id: 'model-lab', label: 'Model Lab' },
  { id: 'explainability', label: 'Explainability' },
  { id: 'market-map', label: 'Market Map' },
];

export function TopNav({ onNavigate }: TopNavProps) {
  const [mobileOpen, setMobileOpen] = useState(false);

  const handleNav = (id: string) => {
    setMobileOpen(false);
    onNavigate(id);
  };

  return (
    <header className="sticky top-0 z-50 border-b border-slate-200/80 bg-[#FAFAF8]/90 backdrop-blur-md">
      <div className="mx-auto flex max-w-[1440px] items-center justify-between gap-8 px-6 py-3.5 lg:px-10">
        {/* Zone 1: Single-line Brand Wordmark */}
        <a
          href="#hero"
          onClick={(e) => {
            e.preventDefault();
            handleNav('hero');
          }}
          className="font-display text-lg font-bold tracking-tight text-[#0F172A] whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-[#14B8A6]"
        >
          EstateVision AI
        </a>

        {/* Zone 2: 5 concise single-line nav links */}
        <nav aria-label="Primary navigation" className="hidden md:flex items-center gap-7">
          {NAV_ITEMS.map((item) => (
            <a
              key={item.id}
              href={`#${item.id}`}
              onClick={(e) => {
                e.preventDefault();
                handleNav(item.id);
              }}
              className="text-sm font-medium text-slate-600 hover:text-[#0F172A] transition-colors duration-150 whitespace-nowrap shrink-0 underline-offset-8 hover:underline decoration-[#14B8A6] decoration-2"
            >
              {item.label}
            </a>
          ))}
        </nav>

        {/* Zone 3: Single Primary Action */}
        <div className="flex items-center gap-3 shrink-0">
          <button
            type="button"
            onClick={() => handleNav('prediction-studio')}
            className="hidden sm:inline-flex items-center justify-center rounded-lg bg-[#0F172A] px-4 py-2 text-xs font-semibold text-white hover:bg-slate-800 transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#14B8A6]"
          >
            Prediction Studio
          </button>

          <button
            type="button"
            aria-label={mobileOpen ? 'Close navigation menu' : 'Open navigation menu'}
            onClick={() => setMobileOpen((prev) => !prev)}
            className="inline-flex md:hidden h-10 w-10 items-center justify-center rounded-lg border border-slate-200 text-[#0F172A] hover:bg-slate-100 cursor-pointer"
          >
            {mobileOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
          </button>
        </div>
      </div>

      {mobileOpen && (
        <div className="md:hidden border-t border-slate-200 bg-[#FAFAF8] px-6 py-4 space-y-2">
          {NAV_ITEMS.map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={() => handleNav(item.id)}
              className="block w-full text-left py-2.5 text-sm font-medium text-slate-700 hover:text-[#0F172A]"
            >
              {item.label}
            </button>
          ))}
          <button
            type="button"
            onClick={() => handleNav('prediction-studio')}
            className="mt-2 w-full rounded-lg bg-[#0F172A] px-4 py-2.5 text-sm font-semibold text-white"
          >
            Prediction Studio
          </button>
        </div>
      )}
    </header>
  );
}
