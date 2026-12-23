const I = ({ d }: { d: string }) => <svg viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d={d} /></svg>;
export const Detect = () => <I d="M3 8V4h4M17 4h4v4M21 16v4h-4M7 20H3v-4M8 15v-3l1.5-3h5L16 12v3zM8 12h8" />;
export const Compare = () => <I d="M12 3v18M8 6H4v12h4M16 6h4v12h-4M16 10l2 2-2 2" />;
export const Full = () => <I d="M9 4H4v5M15 4h5v5M20 15v5h-5M4 15v5h5" />;
export const More = () => <I d="M4 7h10M18 7h2M4 17h2M10 17h10M16 5v4M8 15v4" />;
export const Stop = () => <svg viewBox="0 0 24 24" width="24" height="24" aria-hidden="true"><rect x="6" y="6" width="12" height="12" rx="1.5" fill="currentColor" /></svg>;
