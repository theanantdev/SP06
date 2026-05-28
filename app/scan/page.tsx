"use client";

import { useEffect, useMemo, useRef, useState } from "react";

type BandCount = 3 | 4 | 5 | 6;

type ScanResponse = {
    status: "ok" | "scanning" | "error";
    error?: string;
    message?: string;
    resistor_value?: string;
    detected_colors?: string[];
};

type ManualCalcResponse = {
    band_count: number;
    color_bands: string[];
    resistor: {
        value_ohm: number;
        value_human: string;
        tolerance_percent: number;
        temp_coefficient_ppm_per_c?: number;
    };
    error?: string;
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

const ALL_COLOR_OPTIONS = [...DIGIT_COLORS, ...MULTIPLIER_COLORS].reduce<ColorOption[]>((accumulator, color) => {
    if (!accumulator.some((item) => item.value === color.value)) {
        accumulator.push(color);
    }
    return accumulator;
}, []);

const BAND_LAYOUT: Record<BandCount, number[]> = {
    3: [120, 150, 210],
    4: [112, 142, 198, 258],
    5: [104, 134, 164, 214, 258],
    6: [96, 126, 156, 206, 250, 280],
};

function getBandFields(bandCount: BandCount) {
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
}

function getDefaultManualColors(bandCount: BandCount) {
    const defaults = ["brown", "black", "red", "gold", "gold", "brown"];
    return defaults.slice(0, bandCount);
}

function normalizeBandCount(value: number): BandCount {
    if (value <= 3) return 3;
    if (value === 4) return 4;
    if (value === 5) return 5;
    return 6;
}

function ColorSelect({
    label,
    value,
    options,
    onChange,
}: {
    label: string;
    value: string;
    options: ColorOption[];
    onChange: (value: string) => void;
}) {
    const selected = options.find((option) => option.value === value);

    return (
        <label className="block  bg-white p-3 shadow-sm">
            <span className="mb-2 block text-xs font-black uppercase tracking-[0.2em] text-slate-500">{label}</span>
            <div className="flex items-center gap-3">
                <span
                    className="h-5 w-5 rounded-full border border-slate-300"
                    style={{ backgroundColor: selected?.swatch ?? "#e2e8f0" }}
                />
                <select
                    value={value}
                    onChange={(event) => onChange(event.target.value)}
                    className="w-full rounded-xl border border-slate-300  px-3 py-2 text-sm font-semibold text-slate-900 outline-none transition focus:border-slate-500"
                >
                    {options.map((option) => (
                        <option key={option.value} value={option.value}>
                            {option.label}
                        </option>
                    ))}
                </select>
            </div>
        </label>
    );
}

function ResistorIllustration({
    selectedColors,
    bandCount,
}: {
    selectedColors: string[];
    bandCount: BandCount;
}) {
    const positions = BAND_LAYOUT[bandCount];
    const colorMap = new Map(ALL_COLOR_OPTIONS.map((color) => [color.value, color.swatch]));

    return (
        <svg viewBox="0 0 380 150" className="w-full max-w-2xl">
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

            {positions.map((x, index) => {
                const fill = colorMap.get(selectedColors[index]) ?? "#efe8cf";

                return (
                    <rect
                        key={`${x}-${index}`}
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
    );
}

export default function ScanPage() {
    const videoRef = useRef<HTMLVideoElement | null>(null);
    const canvasRef = useRef<HTMLCanvasElement | null>(null);
    const streamRef = useRef<MediaStream | null>(null);
    const scanTimerRef = useRef<number | null>(null);
    const isSendingRef = useRef(false);

    const [isScanning, setIsScanning] = useState(true);
    const [status, setStatus] = useState<"loading" | "scanning" | "error" | "ready" | "paused">("loading");
    const [resultText, setResultText] = useState("Waiting for camera...");
    const [colors, setColors] = useState<string[]>([]);
    const [error, setError] = useState("");
    const [lastFrame, setLastFrame] = useState("");

    const [manualBandCount, setManualBandCount] = useState<BandCount>(4);
    const [manualColors, setManualColors] = useState<string[]>(getDefaultManualColors(4));
    const [manualResult, setManualResult] = useState("");
    const [manualError, setManualError] = useState("");
    const [manualLoading, setManualLoading] = useState(false);
    const [manualDirty, setManualDirty] = useState(false);
    const manualDirtyRef = useRef(false);

    const scanEndpoint = useMemo(() => `${API_BASE}/resistor-value-by-scan/`, []);
    const calculateEndpoint = useMemo(() => `${API_BASE}/resistor-value-by-color/`, []);

    useEffect(() => {
        if (!isScanning) {
            if (scanTimerRef.current) {
                window.clearTimeout(scanTimerRef.current);
                scanTimerRef.current = null;
            }

            streamRef.current?.getTracks().forEach((track) => track.stop());
            streamRef.current = null;
            setStatus("paused");
            return;
        }

        let cancelled = false;

        const startCamera = async () => {
            try {
                const stream = await navigator.mediaDevices.getUserMedia({
                    video: {
                        facingMode: { ideal: "environment" },
                    },
                    audio: false,
                });

                if (cancelled) {
                    stream.getTracks().forEach((track) => track.stop());
                    return;
                }

                streamRef.current = stream;

                if (videoRef.current) {
                    videoRef.current.srcObject = stream;
                    await videoRef.current.play();
                }

                setStatus("ready");
                setResultText("Camera ready. Scanning...");
                beginScanLoop();
            } catch (cameraError) {
                setStatus("error");
                setError(cameraError instanceof Error ? cameraError.message : "Unable to open camera.");
                setResultText("Camera access is required.");
            }
        };

        const beginScanLoop = () => {
            const scanFrame = async () => {
                if (cancelled || !isScanning || isSendingRef.current) {
                    if (isScanning) {
                        scanTimerRef.current = window.setTimeout(scanFrame, 900);
                    }
                    return;
                }

                const video = videoRef.current;
                const canvas = canvasRef.current;

                if (!video || !canvas || video.videoWidth === 0 || video.videoHeight === 0) {
                    scanTimerRef.current = window.setTimeout(scanFrame, 900);
                    return;
                }

                isSendingRef.current = true;

                try {
                    const targetWidth = 960;
                    const scale = targetWidth / video.videoWidth;
                    canvas.width = targetWidth;
                    canvas.height = Math.round(video.videoHeight * scale);

                    const context = canvas.getContext("2d");
                    if (!context) {
                        throw new Error("Canvas is not available.");
                    }

                    context.drawImage(video, 0, 0, canvas.width, canvas.height);
                    const frame = canvas.toDataURL("image/jpeg", 0.82);
                    setLastFrame(frame);

                    const response = await fetch(scanEndpoint, {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ frame }),
                    });

                    const data = (await response.json()) as ScanResponse;

                    if (!response.ok || data.status === "error") {
                        throw new Error(data.error || data.message || "Scan request failed.");
                    }

                    setStatus("scanning");

                    if (data.resistor_value) {
                        setResultText(data.resistor_value);
                    } else if (data.message) {
                        setResultText(data.message);
                    }

                    const detectedColors = (data.detected_colors ?? []).map((color) => color.toLowerCase());
                    setColors(detectedColors);

                    if (!manualDirtyRef.current && detectedColors.length >= 3) {
                        const nextBandCount = normalizeBandCount(Math.min(detectedColors.length, 6));
                        const defaults = getDefaultManualColors(nextBandCount);
                        setManualBandCount(nextBandCount);
                        setManualColors(
                            Array.from({ length: nextBandCount }, (_, index) => detectedColors[index] ?? defaults[index]),
                        );
                    }

                    setError("");
                } catch (scanError) {
                    setStatus("error");
                    setError(scanError instanceof Error ? scanError.message : "Scan failed.");
                } finally {
                    isSendingRef.current = false;
                    if (isScanning) {
                        scanTimerRef.current = window.setTimeout(scanFrame, 900);
                    }
                }
            };

            scanFrame();
        };

        void startCamera();

        return () => {
            cancelled = true;

            if (scanTimerRef.current) {
                window.clearTimeout(scanTimerRef.current);
            }

            streamRef.current?.getTracks().forEach((track) => track.stop());
            streamRef.current = null;
        };
    }, [isScanning, scanEndpoint]);

    const stopScanning = () => {
        setIsScanning(false);
        setStatus("paused");
    };

    const resumeScanning = () => {
        setError("");
        setIsScanning(true);
    };

    const updateManualBandCount = (bandCount: BandCount) => {
        setManualBandCount(bandCount);
        const defaults = getDefaultManualColors(bandCount);
        setManualColors((prev) => Array.from({ length: bandCount }, (_, index) => prev[index] ?? defaults[index]));
        manualDirtyRef.current = true;
        setManualDirty(true);
    };

    const updateManualColor = (index: number, value: string) => {
        setManualColors((prev) => {
            const next = [...prev];
            next[index] = value;
            return next;
        });
        manualDirtyRef.current = true;
        setManualDirty(true);
    };

    const runManualCalculation = async () => {
        setManualLoading(true);
        setManualError("");

        try {
            const response = await fetch(calculateEndpoint, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    band_count: manualBandCount,
                    color_bands: manualColors,
                }),
            });

            const data = (await response.json()) as ManualCalcResponse;

            if (!response.ok) {
                throw new Error(data.error || "Unable to recalculate resistor value.");
            }

            setManualResult(data.resistor.value_human);
            setResultText(data.resistor.value_human);
        } catch (manualCalculationError) {
            setManualError(
                manualCalculationError instanceof Error
                    ? manualCalculationError.message
                    : "Manual recalculation failed.",
            );
        } finally {
            setManualLoading(false);
        }
    };

    const displaySource = !isScanning && lastFrame ? lastFrame : "";

    return (
        <main className="min-h-screen bg-[radial-gradient(circle_at_top,#ecfeff_0,#f8fafc_40%,#e0f2fe_100%)] p-4 sm:p-8">
            <div className="mx-auto grid w-full max-w-7xl gap-6 lg:grid-cols-[1.2fr_0.8fr]">
                <section className="p-4 sm:p-6">
                    <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
                        <div>
                            <p className="text-xs font-black uppercase tracking-[0.25em] text-slate-500">Live Scan</p>
                            <h1 className="text-3xl font-black text-slate-950">Resistor Scanner</h1>
                        </div>

                        <div className="flex items-center gap-2">
                            <button
                                type="button"
                                onClick={isScanning ? stopScanning : resumeScanning}
                                className="rounded-full border border-slate-900 bg-slate-900 px-4 py-2 text-sm font-bold text-white transition hover:bg-slate-700"
                            >
                                {isScanning ? "Stop scan" : "Resume scan"}
                            </button>

                            <div className="rounded-full border border-slate-200  px-3 py-1 text-sm font-semibold text-slate-700">
                                {status === "ready"
                                    ? "Camera active"
                                    : status === "scanning"
                                        ? "Scanning"
                                        : status === "paused"
                                            ? "Paused"
                                            : status === "loading"
                                                ? "Starting"
                                                : "Error"}
                            </div>
                        </div>
                    </div>

                    <div className="relative overflow-hidden rounded-3xl border border-slate-200 bg-slate-900">
                        {displaySource ? (
                            <img src={displaySource} alt="Frozen resistor scan" className="h-[420px] w-full object-cover sm:h-[560px]" />
                        ) : (
                            <video
                                ref={videoRef}
                                autoPlay
                                playsInline
                                muted
                                className="h-[420px] w-full object-cover sm:h-[460px]"
                            />
                        )}
                        <div className="pointer-events-none absolute inset-x-0 top-1/2 mx-auto h-28 w-[72%] -translate-y-1/2 rounded-[2rem] border-2 border-dashed border-cyan-300/80 bg-cyan-200/10" />
                    </div>
                    <div className="mx-auto mt-0 w-full max-w-7xl sm:p-1">
                        <p className="text-[11px] font-black uppercase tracking-[0.22em] text-slate-500">Current Result</p>

                        <div className="px-3 py-2">
                            <p className="text-xs font-semibold text-slate-500">Resistor value</p>
                            <p className="mt-0.5 text-lg font-black text-slate-950">{resultText}</p>
                        </div>

                        <div className="px-3 py-2">
                            <p className="text-xs font-semibold text-slate-500">Detected colors</p>
                            <p className="mt-1 text-sm font-semibold text-slate-900">
                                {colors.length > 0 ? colors.join(" • ") : "Waiting for a clear resistor view..."}
                            </p>
                        </div>

                        <div className="px-3 py-2">
                            <p className="text-xs font-semibold text-slate-500">Status</p>
                            <p className="mt-1 text-sm font-semibold text-slate-900">
                                {error ? error : isScanning ? "Live scanning is running." : "Scanning is stopped. The last image is frozen."}
                            </p>
                        </div>

                        <p className="mt-1 text-xs leading-5 text-slate-600">
                            Keep the resistor centered in the frame. Use Stop scan to freeze the last reading, then correct it below if needed.
                        </p>
                    </div>

                    <canvas ref={canvasRef} className="hidden" />
                </section>
                <section className="mx-auto mt-6 w-full sm:p-6">
                    <div className="flex flex-wrap items-end justify-between gap-3">
                        <div>
                            <p className="text-xs font-black uppercase tracking-[0.25em] text-slate-500">Manual Correction</p>
                            <h2 className="text-2xl font-black text-slate-950">Fix band colors and recalculate</h2>
                            <p className="mt-1 text-sm text-slate-600">If the live scan is wrong, adjust the bands and color codes below.</p>
                        </div>

                        <div className="rounded-full bg-slate-100 px-3 py-1 text-sm font-semibold text-slate-700">
                            Loaded from scan: {colors.length > 0 ? `${colors.length} band colors` : "no scan yet"}
                        </div>
                    </div>


                    <div className="mt-2  bg-white p-2">
                        <ResistorIllustration selectedColors={manualColors} bandCount={manualBandCount} />
                        {(manualResult || manualError) && (
                            <div className="">
                                <p className="text-xs font-black uppercase tracking-[0.2em] text-slate-500">Manual result</p>
                                {manualError ? (
                                    <p className="mt-2 text-sm font-normal text-red-600">{manualError}</p>
                                ) : (
                                    <p className="mt-2 text-xl font-black text-slate-950">{manualResult}</p>
                                )}
                            </div>
                        )}
                    </div>
                    <label className="blockp-3">
                        <span className="mb-2 block text-xs font-black uppercase tracking-[0.2em] text-slate-500">Band count</span>
                        <select
                            value={manualBandCount}
                            onChange={(event) => updateManualBandCount(Number(event.target.value) as BandCount)}
                            className="w-full rounded-xl border border-slate-300 bg-white px-3 py-2 text-sm font-semibold text-slate-900 outline-none transition focus:border-slate-500"
                        >
                            <option value={3}>3 Band</option>
                            <option value={4}>4 Band</option>
                            <option value={5}>5 Band</option>
                            <option value={6}>6 Band</option>
                        </select>
                    </label>

                    <div className="mt-5 grid gap-4 xl:grid-cols-2">
                        {getBandFields(manualBandCount).map((field, index) => (
                            <ColorSelect
                                key={field.label}
                                label={field.label}
                                value={manualColors[index] ?? field.options[0].value}
                                options={field.options}
                                onChange={(value) => updateManualColor(index, value)}
                            />
                        ))}
                    </div>

                    <div className="mt-5 flex flex-wrap items-center gap-3">
                        <button
                            type="button"
                            onClick={() => void runManualCalculation()}
                            disabled={manualLoading}
                            className="rounded-xl bg-slate-900 px-5 py-3 text-sm font-bold text-white transition hover:bg-slate-700 disabled:cursor-not-allowed disabled:bg-slate-400"
                        >
                            {manualLoading ? "Recalculating..." : "Recalculate value"}
                        </button>

                        <p className="text-sm text-slate-600">The manual value updates from the corrected band colors only.</p>
                    </div>


                </section>
            </div>


        </main>
    );
}
