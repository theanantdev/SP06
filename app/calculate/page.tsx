"use client";

import { useEffect, useMemo, useState } from "react";

type BandCount = 3 | 4 | 5 | 6;

type ResistorResult = {
    value_ohm: number;
    value_human: string;
    tolerance_percent: number;
    temp_coefficient_ppm_per_c?: number;
};

type ApiSuccess = {
    band_count: number;
    color_bands: string[];
    resistor: ResistorResult;
};

type ApiError = {
    error: string;
};

type ColorOption = {
    value: string;
    label: string;
    swatch: string;
    textColor?: string;
};

const API_BASE = process.env.NEXT_PUBLIC_BACKEND_URL ?? "/api/python";

const DIGIT_COLORS: ColorOption[] = [
    { value: "black", label: "Black", swatch: "#111111", textColor: "#f9fafb" },
    { value: "brown", label: "Brown", swatch: "#7a3e10", textColor: "#fef3c7" },
    { value: "red", label: "Red", swatch: "#dc2626", textColor: "#fee2e2" },
    { value: "orange", label: "Orange", swatch: "#ea580c", textColor: "#fff7ed" },
    { value: "yellow", label: "Yellow", swatch: "#facc15", textColor: "#422006" },
    { value: "green", label: "Green", swatch: "#16a34a", textColor: "#dcfce7" },
    { value: "blue", label: "Blue", swatch: "#2563eb", textColor: "#dbeafe" },
    { value: "violet", label: "Violet", swatch: "#7e22ce", textColor: "#f3e8ff" },
    { value: "gray", label: "Gray", swatch: "#9ca3af", textColor: "#111827" },
    { value: "white", label: "White", swatch: "#ffffff", textColor: "#111827" },
];

const MULTIPLIER_COLORS: ColorOption[] = [
    ...DIGIT_COLORS,
    { value: "gold", label: "Gold", swatch: "#d4af37", textColor: "#1f2937" },
    { value: "silver", label: "Silver", swatch: "#c0c0c0", textColor: "#1f2937" },
];

const TOLERANCE_COLORS: ColorOption[] = [
    { value: "brown", label: "Brown", swatch: "#7a3e10", textColor: "#fef3c7" },
    { value: "red", label: "Red", swatch: "#dc2626", textColor: "#fee2e2" },
    { value: "green", label: "Green", swatch: "#16a34a", textColor: "#dcfce7" },
    { value: "blue", label: "Blue", swatch: "#2563eb", textColor: "#dbeafe" },
    { value: "violet", label: "Violet", swatch: "#7e22ce", textColor: "#f3e8ff" },
    { value: "gray", label: "Gray", swatch: "#9ca3af", textColor: "#111827" },
    { value: "gold", label: "Gold", swatch: "#d4af37", textColor: "#1f2937" },
    { value: "silver", label: "Silver", swatch: "#c0c0c0", textColor: "#1f2937" },
];

const TEMPCO_COLORS: ColorOption[] = [
    { value: "black", label: "Black", swatch: "#111111", textColor: "#f9fafb" },
    { value: "brown", label: "Brown", swatch: "#7a3e10", textColor: "#fef3c7" },
    { value: "red", label: "Red", swatch: "#dc2626", textColor: "#fee2e2" },
    { value: "orange", label: "Orange", swatch: "#ea580c", textColor: "#fff7ed" },
    { value: "yellow", label: "Yellow", swatch: "#facc15", textColor: "#422006" },
    { value: "blue", label: "Blue", swatch: "#2563eb", textColor: "#dbeafe" },
    { value: "violet", label: "Violet", swatch: "#7e22ce", textColor: "#f3e8ff" },
    { value: "white", label: "White", swatch: "#ffffff", textColor: "#111827" },
];

const BAND_LAYOUT: Record<BandCount, number[]> = {
    3: [120, 150, 210],
    4: [112, 142, 198, 258],
    5: [104, 134, 164, 214, 258],
    6: [96, 126, 156, 206, 250, 280],
};

const EMPTY_BAND_COLOR = "#efe8cf";

const buildBandConfig = (bandCount: BandCount) => {
    if (bandCount === 3) {
        return [
            { label: "1st Band", options: DIGIT_COLORS },
            { label: "2nd Band", options: DIGIT_COLORS },
            { label: "Multiplier", options: MULTIPLIER_COLORS },
        ];
    }

    if (bandCount === 4) {
        return [
            { label: "1st Band", options: DIGIT_COLORS },
            { label: "2nd Band", options: DIGIT_COLORS },
            { label: "Multiplier", options: MULTIPLIER_COLORS },
            { label: "Tolerance", options: TOLERANCE_COLORS },
        ];
    }

    if (bandCount === 5) {
        return [
            { label: "1st Band", options: DIGIT_COLORS },
            { label: "2nd Band", options: DIGIT_COLORS },
            { label: "3rd Band", options: DIGIT_COLORS },
            { label: "Multiplier", options: MULTIPLIER_COLORS },
            { label: "Tolerance", options: TOLERANCE_COLORS },
        ];
    }

    return [
        { label: "1st Band", options: DIGIT_COLORS },
        { label: "2nd Band", options: DIGIT_COLORS },
        { label: "3rd Band", options: DIGIT_COLORS },
        { label: "Multiplier", options: MULTIPLIER_COLORS },
        { label: "Tolerance", options: TOLERANCE_COLORS },
        { label: "Temp Coefficient", options: TEMPCO_COLORS },
    ];
};

function ColorChip({
    checked,
    name,
    color,
    onChange,
}: {
    checked: boolean;
    name: string;
    color: ColorOption;
    onChange: (value: string) => void;
}) {
    return (
        <label
            className={`inline-flex cursor-pointer items-center gap-2 rounded-full border px-3 py-2 text-sm font-semibold transition-all ${checked
                ? "border-slate-800 shadow-[0_6px_20px_rgba(15,23,42,0.22)]"
                : "border-slate-300 hover:border-slate-500"
                }`}
            style={{ backgroundColor: checked ? "#f8fafc" : "#ffffff" }}
        >
            <input
                type="radio"
                name={name}
                value={color.value}
                checked={checked}
                onChange={() => onChange(color.value)}
                className="sr-only"
            />
            <span
                className="h-4 w-4 rounded-full border border-slate-400"
                style={{ backgroundColor: color.swatch }}
            />
            <span
                className="rounded px-2 py-[2px]"
                style={{ backgroundColor: color.swatch, color: color.textColor ?? "#111827" }}
            >
                {color.label}
            </span>
            {checked && (
                <span className="ml-1 inline-flex h-5 w-5 items-center justify-center rounded-full bg-slate-900 text-[11px] font-black text-white">
                    ✓
                </span>
            )}
        </label>
    );
}

function ResistorIllustration({
    selectedColors,
    bandCount,
    result,
}: {
    selectedColors: (string | null)[];
    bandCount: BandCount;
    result: ResistorResult | null;
}) {
    const positions = BAND_LAYOUT[bandCount];
    const colorMap = new Map([...DIGIT_COLORS, ...MULTIPLIER_COLORS].map((c) => [c.value, c.swatch]));

    return (
        <div>

            <svg viewBox="0 0 380 150" className="w-full max-w-sm mx-auto">
                <defs>
                    <linearGradient id="bodyShade" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="0%" stopColor="#f7f3df" />
                        <stop offset="45%" stopColor="#ece4c8" />
                        <stop offset="100%" stopColor="#d8cfb0" />
                    </linearGradient>
                </defs>

                <line x1="0" y1="74" x2="58" y2="74" stroke="#4b5563" strokeWidth="4" />
                <line x1="322" y1="74" x2="380" y2="74" stroke="#4b5563" strokeWidth="4" />
                <rect x="58" y="36" rx="28" ry="28" width="264" height="76" fill="url(#bodyShade)" stroke="#374151" strokeWidth="2" />

                {positions.map((x, idx) => {
                    const selected = selectedColors[idx];
                    const fill = selected ? colorMap.get(selected) ?? EMPTY_BAND_COLOR : EMPTY_BAND_COLOR;

                    return (
                        <rect
                            key={`${x}-${idx}`}
                            x={x}
                            y="36"
                            width="16"
                            height="76"
                            fill={fill}
                            stroke="#334155"
                            strokeWidth="0.7"
                        />
                    );
                })}
            </svg>
            <div>
                {result ? (
                    <div className="mt-1 rounded-lg bg-green-50 p-4 text-sm text-green-800">
                        <p><strong>Calculated Value:</strong> {result.value_human} ({result.value_ohm} Ω)</p>
                        <p><strong>Tolerance:</strong> ±{result.tolerance_percent}%</p>
                        {result.temp_coefficient_ppm_per_c !== undefined && (
                            <p><strong>Temp Coefficient:</strong> {result.temp_coefficient_ppm_per_c} ppm/°C</p>
                        )}
                    </div>
                ) : (
                    <div className="mt-4 rounded-lg bg-yellow-50 p-4 text-sm text-yellow-800">
                        Select all band colors to see the calculated resistor value.
                    </div>
                )}
            </div>
        </div>

    );
}

export default function CalculatePage() {
    const [bandCount, setBandCount] = useState<BandCount>(4);
    const [selectedColors, setSelectedColors] = useState<(string | null)[]>(Array(4).fill(null));
    const [result, setResult] = useState<ResistorResult | null>(null);
    const [error, setError] = useState<string>("");
    const [isLoading, setIsLoading] = useState(false);

    const bandConfig = useMemo(() => buildBandConfig(bandCount), [bandCount]);

    const allBandsSelected = selectedColors.length === bandCount && selectedColors.every(Boolean);

    useEffect(() => {
        setSelectedColors(Array(bandCount).fill(null));
        setResult(null);
        setError("");
    }, [bandCount]);

    const runCalculation = async () => {
        if (!allBandsSelected) return;

        setIsLoading(true);
        setError("");

        try {
            const response = await fetch(`${API_BASE}/resistor-value-by-color/`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    band_count: bandCount,
                    color_bands: selectedColors,
                }),
            });

            if (!response.ok) {
                const err = (await response.json()) as ApiError;
                throw new Error(err.error || "Unable to calculate resistor value.");
            }

            const data = (await response.json()) as ApiSuccess;
            setResult(data.resistor);
        } catch (fetchError) {
            const message = fetchError instanceof Error ? fetchError.message : "Unexpected error";
            setError(message);
            setResult(null);
        } finally {
            setIsLoading(false);
        }
    };

    useEffect(() => {
        if (allBandsSelected) {
            void runCalculation();
        }
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [allBandsSelected, selectedColors.join("|"), bandCount]);

    const updateColor = (index: number, color: string) => {
        setSelectedColors((prev) => {
            const next = [...prev];
            next[index] = color;
            return next;
        });
    };

    return (
        <main className="min-h-screen bg-slate-100 p-4 sm:p-8">
            <div className="mx-auto w-full max-w-7xl rounded-3xl  sm:p-8">
                <div className="mb-6 flex flex-wrap items-end justify-between gap-3">
                    <div>
                        <p className="text-xs font-bold uppercase tracking-[0.2em] text-slate-500">Electronics Tool</p>
                        <h1 className="text-3xl font-black text-slate-900 sm:text-4xl">Resistor Value Calculator</h1>
                        <p className="mt-1 text-sm text-slate-600">Pick band count and colors, then get instant value with a visual resistor preview.</p>
                    </div>

                    <label className="rounded-xl border border-slate-300 bg-slate-50 px-3 py-2 text-sm font-semibold text-slate-700">
                        Number of Bands
                        <select
                            value={bandCount}
                            onChange={(e) => setBandCount(Number(e.target.value) as BandCount)}
                            className="ml-2 rounded-lg border border-slate-300 bg-white px-2 py-1 text-base font-bold text-slate-900"
                        >
                            <option value={3}>3 Band</option>
                            <option value={4}>4 Band</option>
                            <option value={5}>5 Band</option>
                            <option value={6}>6 Band</option>
                        </select>
                    </label>
                </div>

                <div className=" border-slate-200 bg-gradient-to-br from-white to-amber-50 p-4">
                    <ResistorIllustration selectedColors={selectedColors} bandCount={bandCount} result={result} />
                </div>

                <div className="mt-2 space-y-1">
                    {bandConfig.map((band, index) => (
                        <section key={band.label} className=" p-1">
                            <h2 className="mb-1 text-lg font-extrabold text-slate-800">{band.label} Color</h2>
                            <div className="flex flex-wrap gap-2">
                                {band.options.map((color) => (
                                    <ColorChip
                                        key={`${band.label}-${color.value}`}
                                        checked={selectedColors[index] === color.value}
                                        name={`band-${index}`}
                                        color={color}
                                        onChange={(value) => updateColor(index, value)}
                                    />
                                ))}
                            </div>
                        </section>
                    ))}
                </div>

                <div className="mt-8 flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
                    <button
                        type="button"
                        onClick={() => void runCalculation()}
                        disabled={!allBandsSelected || isLoading}
                        className="inline-flex items-center justify-center rounded-xl bg-slate-900 px-6 py-3 text-base font-bold text-white shadow-lg transition hover:bg-slate-700 disabled:cursor-not-allowed disabled:bg-slate-400"
                    >
                        {isLoading ? "Calculating..." : "Calculate"}
                    </button>

                    {!allBandsSelected && (
                        <p className="text-sm font-semibold text-slate-600">Select all {bandCount} band colors to auto-calculate.</p>
                    )}
                </div>

            </div>
        </main>
    );
}
