"use client";

import { useEffect, useMemo, useRef, useState } from "react";

type BandCount = 3 | 4 | 5 | 6;

type AiResponse = {
    status: "ok" | "scanning" | "error";
    analysis_source?: string;
    error?: string;
    message?: string;
    resistor_value?: string;
    detected_colors?: string[];
    band_count?: number;
    cropped_image_base64?: string;
    annotated_image_base64?: string;
    resistor?: {
        value_ohm: number;
        value_human: string;
        tolerance_percent: number;
        temp_coefficient_ppm_per_c?: number;
    };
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
};

const API_BASE = process.env.NEXT_PUBLIC_BACKEND_URL ?? "/api/python";

const DIGIT_COLORS: ColorOption[] = [
    { value: "black", label: "Black", swatch: "#111111" },
    { value: "brown", label: "Brown", swatch: "#7a3e10" },
    { value: "red", label: "Red", swatch: "#dc2626" },
    { value: "orange", label: "Orange", swatch: "#ea580c" },
    { value: "yellow", label: "Yellow", swatch: "#facc15" },
    { value: "green", label: "Green", swatch: "#16a34a" },
    { value: "blue", label: "Blue", swatch: "#2563eb" },
    { value: "violet", label: "Violet", swatch: "#7e22ce" },
    { value: "gray", label: "Gray", swatch: "#9ca3af" },
    { value: "white", label: "White", swatch: "#ffffff" },
];

const MULTIPLIER_COLORS: ColorOption[] = [
    ...DIGIT_COLORS,
    { value: "gold", label: "Gold", swatch: "#d4af37" },
    { value: "silver", label: "Silver", swatch: "#c0c0c0" },
];

const TOLERANCE_COLORS: ColorOption[] = [
    { value: "brown", label: "Brown", swatch: "#7a3e10" },
    { value: "red", label: "Red", swatch: "#dc2626" },
    { value: "green", label: "Green", swatch: "#16a34a" },
    { value: "blue", label: "Blue", swatch: "#2563eb" },
    { value: "violet", label: "Violet", swatch: "#7e22ce" },
    { value: "gray", label: "Gray", swatch: "#9ca3af" },
    { value: "gold", label: "Gold", swatch: "#d4af37" },
    { value: "silver", label: "Silver", swatch: "#c0c0c0" },
];

const TEMPCO_COLORS: ColorOption[] = [
    { value: "black", label: "Black", swatch: "#111111" },
    { value: "brown", label: "Brown", swatch: "#7a3e10" },
    { value: "red", label: "Red", swatch: "#dc2626" },
    { value: "orange", label: "Orange", swatch: "#ea580c" },
    { value: "yellow", label: "Yellow", swatch: "#facc15" },
    { value: "blue", label: "Blue", swatch: "#2563eb" },
    { value: "violet", label: "Violet", swatch: "#7e22ce" },
    { value: "white", label: "White", swatch: "#ffffff" },
];

function buildBandFields(bandCount: BandCount) {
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

function getDefaultBands(bandCount: BandCount) {
    return bandCount === 3 ? ["brown", "black", "red"] : bandCount === 4 ? ["yellow", "violet", "red", "gold"] : bandCount === 5 ? ["brown", "black", "black", "red", "gold"] : ["brown", "black", "black", "red", "gold", "brown"];
}

function mergeManualColors(bandCount: BandCount, current: string[]) {
    const defaults = getDefaultBands(bandCount);
    return Array.from({ length: bandCount }, (_, index) => current[index] ?? defaults[index]);
}

function getFieldsForManual(bandCount: BandCount) {
    return buildBandFields(bandCount);
}

function CompactCard({
    title,
    value,
}: {
    title: string;
    value: string;
}) {
    return (
        <div className="px-3 py-2">
            <p className="text-[11px] font-bold uppercase tracking-[0.18em] text-slate-500">{title}</p>
            <p className="mt-1 text-sm font-semibold text-slate-900">{value}</p>
        </div>
    );
}

export default function AiScanPage() {
    const videoRef = useRef<HTMLVideoElement | null>(null);
    const fileInputRef = useRef<HTMLInputElement | null>(null);
    const canvasRef = useRef<HTMLCanvasElement | null>(null);
    const streamRef = useRef<MediaStream | null>(null);

    const [cameraOn, setCameraOn] = useState(true);
    const [imagePreview, setImagePreview] = useState("");
    const [loading, setLoading] = useState(false);
    const [status, setStatus] = useState("Ready");
    const [result, setResult] = useState<AiResponse | null>(null);
    const [error, setError] = useState("");
    const [manualBandCount, setManualBandCount] = useState<BandCount>(4);
    const [manualColors, setManualColors] = useState<string[]>(getDefaultBands(4));
    const [manualResult, setManualResult] = useState("");
    const [manualLoading, setManualLoading] = useState(false);
    const [manualError, setManualError] = useState("");

    const aiEndpoint = useMemo(() => `${API_BASE}/resistor-value-by-ai/`, []);
    const calculateEndpoint = useMemo(() => `${API_BASE}/resistor-value-by-color/`, []);

    useEffect(() => {
        if (!cameraOn) {
            streamRef.current?.getTracks().forEach((track) => track.stop());
            streamRef.current = null;
            return;
        }

        let cancelled = false;

        const startCamera = async () => {
            try {
                const stream = await navigator.mediaDevices.getUserMedia({
                    video: { facingMode: { ideal: "environment" } },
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
                setStatus("Camera ready");
            } catch (cameraError) {
                setStatus("Camera unavailable");
                setError(cameraError instanceof Error ? cameraError.message : "Unable to open camera.");
            }
        };

        void startCamera();

        return () => {
            cancelled = true;
            streamRef.current?.getTracks().forEach((track) => track.stop());
            streamRef.current = null;
        };
    }, [cameraOn]);

    const sendImageToApi = async (image: string, useAi = false) => {
        setLoading(true);
        setError("");
        setStatus(useAi ? "Enhancing with AI..." : "Analyzing locally...");

        try {
            const response = await fetch(aiEndpoint, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ image, use_ai: useAi }),
            });

            const data = (await response.json()) as AiResponse;
            if (!response.ok || data.status === "error") {
                throw new Error(data.error || data.message || "AI scan failed.");
            }

            setResult(data);
            setStatus(data.analysis_source ? `Analyzed with ${data.analysis_source}` : "Analysis complete");

            const detected = (data.detected_colors ?? []).map((color) => color.toLowerCase());
            if (detected.length > 0) {
                const nextBandCount = (data.band_count as BandCount) || (detected.length >= 6 ? 6 : detected.length >= 5 ? 5 : detected.length >= 4 ? 4 : 3);
                setManualBandCount(nextBandCount);
                setManualColors(Array.from({ length: nextBandCount }, (_, index) => detected[index] ?? getDefaultBands(nextBandCount)[index]));
            }

            if (data.resistor?.value_human) {
                setManualResult(data.resistor.value_human);
            } else if (data.resistor_value) {
                setManualResult(data.resistor_value);
            }
        } catch (apiError) {
            setError(apiError instanceof Error ? apiError.message : "Analysis failed.");
        } finally {
            setLoading(false);
        }
    };

    const captureFromCamera = async () => {
        const video = videoRef.current;
        const canvas = canvasRef.current;
        if (!video || !canvas || video.videoWidth === 0 || video.videoHeight === 0) {
            setError("Camera is not ready yet.");
            return;
        }

        const targetWidth = 960;
        const scale = targetWidth / video.videoWidth;
        canvas.width = targetWidth;
        canvas.height = Math.round(video.videoHeight * scale);

        const context = canvas.getContext("2d");
        if (!context) {
            setError("Canvas is not available.");
            return;
        }

        context.drawImage(video, 0, 0, canvas.width, canvas.height);
        const image = canvas.toDataURL("image/jpeg", 0.9);
        setImagePreview(image);
        setCameraOn(false);
        await sendImageToApi(image, false);
    };

    const handleUpload = async (event: React.ChangeEvent<HTMLInputElement>) => {
        const file = event.target.files?.[0];
        if (!file) return;

        const reader = new FileReader();
        reader.onload = async () => {
            const image = String(reader.result ?? "");
            setImagePreview(image);
            setCameraOn(false);
            await sendImageToApi(image, false);
        };
        reader.readAsDataURL(file);
    };

    const enhanceWithAi = async () => {
        if (!imagePreview) {
            setError("Capture or upload an image before using AI enhancement.");
            return;
        }
        await sendImageToApi(imagePreview, true);
    };

    const updateManualBandCount = (bandCount: BandCount) => {
        setManualBandCount(bandCount);
        setManualColors((prev) => mergeManualColors(bandCount, prev));
        setManualResult("");
        setManualError("");
    };

    const updateManualColor = (index: number, value: string) => {
        setManualColors((prev) => {
            const next = [...prev];
            next[index] = value;
            return next;
        });
    };

    const recalculateManualValue = async () => {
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
            setResult((prev) =>
                prev
                    ? { ...prev, resistor_value: data.resistor.value_human, detected_colors: manualColors }
                    : prev,
            );
        } catch (manualError) {
            setManualError(manualError instanceof Error ? manualError.message : "Manual recalculation failed.");
        } finally {
            setManualLoading(false);
        }
    };

    const manualFields = getFieldsForManual(manualBandCount);

    return (
        <main className="min-h-screen  p-4 sm:p-8">
            <div className="mx-auto grid w-full max-w-7xl xl:grid-cols-[1.1fr_0.9fr]">
                <section className="">
                    <div className="flex flex-wrap items-center justify-between gap-3">
                        <div>
                            <p className="text-xs font-black uppercase tracking-[0.25em] text-slate-500">AI Scan</p>
                            <h1 className="text-3xl font-black text-slate-950">AI Resistor Analyzer</h1>
                            <p className="mt-1 text-sm text-slate-600">Upload an image or capture from camera, then send it directly to the AI route.</p>
                        </div>


                    </div>

                    <div className="mt-5 grid gap-4 lg:grid-cols-[1.1fr_0.9fr]">
                        <div className=" bg-slate-900 p-3">
                            {imagePreview ? (
                                <img src={imagePreview} alt="Selected resistor" className="h-[360px] w-full rounded-2xl object-cover" />
                            ) : (
                                <video ref={videoRef} autoPlay playsInline muted className="h-[360px] w-full rounded-2xl object-cover" />
                            )}
                            <canvas ref={canvasRef} className="hidden" />
                        </div>

                        <div className="space-y-3  p-4">
                            <div className="grid gap-2 sm:grid-cols-2">
                                <button
                                    type="button"
                                    onClick={() => {
                                        setImagePreview("");
                                        setError("");
                                        setStatus("Opening camera...");
                                        setCameraOn(true);
                                    }}
                                    className="rounded-xl bg-slate-900 px-4 py-3 text-sm font-bold text-white transition hover:bg-slate-700"
                                >
                                    Open camera
                                </button>
                                <button
                                    type="button"
                                    onClick={() => void captureFromCamera()}
                                    className=" px-4 py-3 text-sm font-bold text-slate-900 transition hover:bg-slate-100"
                                >
                                    Capture image
                                </button>
                            </div>

                            <button
                                type="button"
                                onClick={() => void enhanceWithAi()}
                                className="w-full rounded-xl border border-slate-300 px-4 py-3 text-sm font-bold text-slate-900 transition hover:bg-slate-100"
                            >
                                Enhance result with AI
                            </button>

                            <button
                                type="button"
                                onClick={() => fileInputRef.current?.click()}
                                className="w-full  px-4 py-3 text-sm font-bold text-slate-900 transition hover:bg-slate-100"
                            >
                                Upload from gallery
                            </button>
                            <input ref={fileInputRef} type="file" accept="image/*" className="hidden" onChange={handleUpload} />

                            <div className=" p-3">
                                <p className="text-xs font-black uppercase tracking-[0.2em] text-slate-500">Status</p>
                                <p className="mt-1 text-sm font-semibold text-slate-900">{loading ? "Sending image to AI..." : status}</p>
                                {error ? <p className="mt-2 text-sm font-semibold text-red-600">{error}</p> : null}
                            </div>
                        </div>
                    </div>

                    <div className="p-1">
                        <p className="text-xs font-black uppercase tracking-[0.2em] text-slate-500">AI Result</p>
                        <div className="grid gap-1">
                            <CompactCard title="Value" value={result?.resistor_value || result?.resistor?.value_human || manualResult || "Waiting for analysis..."} />
                            <CompactCard title="Colors" value={(result?.detected_colors?.length ?? 0) > 0 ? result!.detected_colors!.join(" • ") : "No colors detected yet"} />
                            <CompactCard title="Source" value={result?.analysis_source || "-"} />
                        </div>
                    </div>
                </section>

                <aside className=" p-4">
                    <p className="text-xs font-black uppercase tracking-[0.25em] text-slate-500">Manual Correction</p>
                    <h2 className="mt-1 text-2xl font-black text-slate-950">Fix band colors and recalculate</h2>
                    <p className="mt-1 text-sm text-slate-600">If AI or the crop is off, manually correct the band count and colors here.</p>

                    <label className="mt-4 block p-3">
                        <span className="mb-2 block text-xs font-black uppercase tracking-[0.2em] text-slate-500">Band count</span>
                        <select
                            value={manualBandCount}
                            onChange={(event) => updateManualBandCount(Number(event.target.value) as BandCount)}
                            className="w-full  px-3 py-2 text-sm font-semibold text-slate-900"
                        >
                            <option value={3}>3 Band</option>
                            <option value={4}>4 Band</option>
                            <option value={5}>5 Band</option>
                            <option value={6}>6 Band</option>
                        </select>
                    </label>

                    <div className="mt-4 space-y-3">
                        {manualFields.map((field, index) => (
                            <label key={field.label} className="block p-3">
                                <span className="mb-2 block text-xs font-black uppercase tracking-[0.2em] text-slate-500">{field.label}</span>
                                <div className="flex items-center gap-3">
                                    <span
                                        className="h-5 w-5 rounded-full border border-slate-300"
                                        style={{ backgroundColor: field.options.find((option) => option.value === manualColors[index])?.swatch || "#e2e8f0" }}
                                    />
                                    <select
                                        value={manualColors[index]}
                                        onChange={(event) => updateManualColor(index, event.target.value)}
                                        className="w-full  px-3 py-2 text-sm font-semibold text-slate-900 rounded-full"
                                        style={{ backgroundColor: field.options.find((option) => option.value === manualColors[index])?.swatch || "#ffffff" }}
                                    >
                                        {field.options.map((option) => (
                                            <option key={option.value} value={option.value}>
                                                {option.label}
                                            </option>
                                        ))}
                                    </select>
                                </div>
                            </label>
                        ))}
                    </div>

                    <button
                        type="button"
                        onClick={() => void recalculateManualValue()}
                        disabled={manualLoading}
                        className="mt-4 w-full rounded-xl bg-slate-900 px-4 py-3 text-sm font-bold text-white transition hover:bg-slate-700 disabled:cursor-not-allowed disabled:bg-slate-400"
                    >
                        {manualLoading ? "Recalculating..." : "Recalculate value"}
                    </button>

                    {(manualResult || manualError) && (
                        <div className="mt-4 rounded-2xl border border-slate-200 bg-slate-50 p-3">
                            <p className="text-xs font-black uppercase tracking-[0.2em] text-slate-500">Manual result</p>
                            {manualError ? (
                                <p className="mt-2 text-sm font-semibold text-red-600">{manualError}</p>
                            ) : (
                                <p className="mt-2 text-lg font-black text-slate-950">{manualResult}</p>
                            )}
                        </div>
                    )}
                </aside>
            </div>
        </main>
    );
}
