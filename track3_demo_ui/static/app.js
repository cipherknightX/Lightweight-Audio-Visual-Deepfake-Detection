/**
 * Lightweight Audio-Visual Deepfake Detector - Frontend Application Logic
 */

document.addEventListener("DOMContentLoaded", () => {
    // DOM Elements
    const dropZone = document.getElementById("dropZone");
    const fileInput = document.getElementById("fileInput");
    const videoPreviewWrapper = document.getElementById("videoPreviewWrapper");
    const videoPlayer = document.getElementById("videoPlayer");
    const videoDetails = document.getElementById("videoDetails");
    const previewLabel = document.getElementById("previewLabel");
    const analyzeBtn = document.getElementById("analyzeBtn");
    const loadingState = document.getElementById("loadingState");
    const loadingDetail = document.getElementById("loadingDetail");

    const emptyState = document.getElementById("emptyState");
    const resultsContent = document.getElementById("resultsContent");
    const verdictBanner = document.getElementById("verdictBanner");
    const verdictBadge = document.getElementById("verdictBadge");
    const verdictTitle = document.getElementById("verdictTitle");
    const verdictConfidence = document.getElementById("verdictConfidence");
    const verdictRisk = document.getElementById("verdictRisk");

    const diagnosisPill = document.getElementById("diagnosisPill");
    const diagnosisTitle = document.getElementById("diagnosisTitle");
    const diagnosisDesc = document.getElementById("diagnosisDesc");

    const scoreM = document.getElementById("scoreM");
    const barM = document.getElementById("barM");
    const scoreV = document.getElementById("scoreV");
    const barV = document.getElementById("barV");
    const scoreA = document.getElementById("scoreA");
    const barA = document.getElementById("barA");

    const timelineChart = document.getElementById("timelineChart");
    const segmentInspector = document.getElementById("segmentInspector");

    const diagLatency = document.getElementById("diagLatency");
    const diagFPS = document.getElementById("diagFPS");
    const diagSegments = document.getElementById("diagSegments");
    const diagMode = document.getElementById("diagMode");

    let currentFile = null;
    let currentSampleId = null;

    // =========================================================================
    // 1. File Upload & Drag-and-Drop
    // =========================================================================

    dropZone.addEventListener("click", () => fileInput.click());

    dropZone.addEventListener("dragover", (e) => {
        e.preventDefault();
        dropZone.classList.add("dragover");
    });

    dropZone.addEventListener("dragleave", () => {
        dropZone.classList.remove("dragover");
    });

    dropZone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropZone.classList.remove("dragover");
        if (e.dataTransfer.files.length > 0) {
            handleFileSelection(e.dataTransfer.files[0]);
        }
    });

    fileInput.addEventListener("change", (e) => {
        if (e.target.files.length > 0) {
            handleFileSelection(e.target.files[0]);
        }
    });

    function handleFileSelection(file) {
        currentFile = file;
        currentSampleId = null;

        // Clear active states on sample cards
        document.querySelectorAll(".sample-card").forEach(c => c.classList.remove("active"));

        // Setup Video Preview
        const url = URL.createObjectURL(file);
        videoPlayer.src = url;
        previewLabel.textContent = `Uploaded Video Preview: ${file.name}`;
        videoDetails.textContent = `Size: ${(file.size / (1024 * 1024)).toFixed(2)} MB | Type: ${file.type || 'video/mp4'}`;
        videoPreviewWrapper.style.display = "block";
    }

    // =========================================================================
    // 2. Pre-loaded Sample Actions
    // =========================================================================

    document.querySelectorAll(".preview-btn").forEach(btn => {
        btn.addEventListener("click", (e) => {
            e.stopPropagation();
            const sampleId = btn.getAttribute("data-sample-id");
            previewSample(sampleId);
        });
    });

    document.querySelectorAll(".test-sample-btn").forEach(btn => {
        btn.addEventListener("click", (e) => {
            e.stopPropagation();
            const sampleId = btn.getAttribute("data-sample-id");
            previewSample(sampleId);
            runSampleAnalysis(sampleId);
        });
    });

    function previewSample(sampleId) {
        currentFile = null;
        currentSampleId = sampleId;

        // Highlight sample card
        document.querySelectorAll(".sample-card").forEach(c => {
            if (c.getAttribute("data-sample-id") === sampleId) {
                c.classList.add("active");
            } else {
                c.classList.remove("active");
            }
        });

        // Set video player to stream from server endpoint
        videoPlayer.src = `/sample_video/${sampleId}`;
        previewLabel.textContent = `Demo Sample Preview: ${sampleId}`;
        videoDetails.textContent = `Pre-loaded demo scenario: ${sampleId}`;
        videoPreviewWrapper.style.display = "block";
    }

    // =========================================================================
    // 3. Analysis Triggers & API Calls
    // =========================================================================

    analyzeBtn.addEventListener("click", () => {
        if (currentSampleId) {
            runSampleAnalysis(currentSampleId);
        } else if (currentFile) {
            runFileUploadAnalysis(currentFile);
        } else {
            alert("Please select a sample scenario or upload a video file first.");
        }
    });

    async function runFileUploadAnalysis(file) {
        setLoading(true, "Extracting video frames, SRM noise residuals, lip geometry & audio MFCCs...");
        const formData = new FormData();
        formData.append("file", file);

        try {
            const resp = await fetch("/predict", {
                method: "POST",
                body: formData,
            });

            if (!resp.ok) {
                const errData = await resp.json();
                throw new Error(errData.message || `Server responded with ${resp.status}`);
            }

            const data = await resp.json();
            renderResults(data);
        } catch (err) {
            alert(`Analysis failed: ${err.message}`);
        } finally {
            setLoading(false);
        }
    }

    async function runSampleAnalysis(sampleId) {
        setLoading(true, `Analyzing demo sample '${sampleId}'...`);

        try {
            const resp = await fetch(`/predict_sample/${sampleId}`, {
                method: "POST",
            });

            if (!resp.ok) {
                const errData = await resp.json();
                throw new Error(errData.message || `Server responded with ${resp.status}`);
            }

            const data = await resp.json();
            renderResults(data);
        } catch (err) {
            alert(`Sample analysis failed: ${err.message}`);
        } finally {
            setLoading(false);
        }
    }

    function setLoading(isLoading, message = "") {
        if (isLoading) {
            loadingState.style.display = "block";
            loadingDetail.textContent = message;
            analyzeBtn.disabled = true;
            analyzeBtn.style.opacity = "0.6";
        } else {
            loadingState.style.display = "none";
            analyzeBtn.disabled = false;
            analyzeBtn.style.opacity = "1.0";
        }
    }

    // =========================================================================
    // 4. Results Rendering
    // =========================================================================

    function renderResults(data) {
        emptyState.style.display = "none";
        resultsContent.style.display = "block";

        const isReal = data.prediction === "REAL";
        const confPercent = isReal
            ? ((1.0 - data.final_prob) * 100).toFixed(1)
            : (data.final_prob * 100).toFixed(1);

        // 1. Verdict Banner
        verdictBanner.className = `verdict-banner ${isReal ? 'real' : 'fake'}`;
        verdictBadge.textContent = data.prediction;
        verdictTitle.textContent = isReal ? "Authentic Media Verified" : "Manipulated Deepfake Detected";
        verdictConfidence.textContent = `Confidence: ${confPercent}% (Score: ${data.final_prob.toFixed(3)})`;
        verdictRisk.textContent = data.risk_level ? `${data.risk_level} RISK` : (isReal ? 'LOW RISK' : 'HIGH RISK');

        // 2. Modality Diagnosis Card
        diagnosisPill.textContent = data.modality_diagnosis;
        diagnosisTitle.textContent = data.diagnosis_title || `Diagnosis: ${data.modality_diagnosis}`;
        diagnosisDesc.textContent = data.diagnosis_description || "";

        // 3. Scores
        scoreM.textContent = data.final_prob.toFixed(3);
        barM.style.width = `${Math.min(100, Math.max(0, data.final_prob * 100))}%`;
        barM.style.background = isReal ? 'var(--color-real)' : 'var(--color-fake)';

        scoreV.textContent = data.visual_prob.toFixed(3);
        barV.style.width = `${Math.min(100, Math.max(0, data.visual_prob * 100))}%`;
        barV.style.background = data.visual_prob >= 0.5 ? 'var(--color-fake)' : 'var(--color-real)';

        scoreA.textContent = data.audio_prob.toFixed(3);
        barA.style.width = `${Math.min(100, Math.max(0, data.audio_prob * 100))}%`;
        barA.style.background = data.audio_prob >= 0.5 ? 'var(--color-fake)' : 'var(--color-real)';

        // 4. Segment-Level Timeline
        renderTimeline(data.segments || []);

        // 5. Diagnostics
        diagLatency.textContent = `${data.latency_ms} ms`;
        diagFPS.textContent = `${data.inference_fps} FPS`;
        diagSegments.textContent = `${data.num_segments} windows`;
        diagMode.textContent = data.metadata?.is_mock ? "Mock Mode" : "PyTorch CPU";
    }

    function renderTimeline(segments) {
        timelineChart.innerHTML = "";
        segmentInspector.innerHTML = `<span class="inspector-hint">Hover or click a segment above to inspect detailed second-by-second scores.</span>`;

        if (!segments || segments.length === 0) {
            timelineChart.innerHTML = `<span style="color: var(--text-muted); font-size: 0.8rem;">No segment data available</span>`;
            return;
        }

        segments.forEach((seg, idx) => {
            const col = document.createElement("div");
            col.className = "timeline-col";
            col.setAttribute("data-idx", idx);

            const mHeight = Math.max(4, Math.round(seg.final_prob * 80));
            const vHeight = Math.max(4, Math.round(seg.visual_prob * 80));
            const aHeight = Math.max(4, Math.round(seg.audio_prob * 80));

            const mColor = seg.final_prob >= 0.5 ? 'var(--color-fake)' : 'var(--color-real)';
            const vColor = seg.visual_prob >= 0.5 ? 'var(--color-fake)' : 'var(--accent-blue)';
            const aColor = seg.audio_prob >= 0.5 ? 'var(--color-warning)' : 'var(--accent-purple)';

            col.innerHTML = `
                <div class="timeline-bars-wrapper" title="Sec ${seg.start_time}-${seg.end_time}s">
                    <div class="bar-segment m-bar" style="height: ${mHeight}px; background: ${mColor};"></div>
                    <div class="bar-segment v-bar" style="height: ${vHeight}px; background: ${vColor};"></div>
                    <div class="bar-segment a-bar" style="height: ${aHeight}px; background: ${aColor};"></div>
                </div>
                <span class="timeline-label">${seg.start_time}s</span>
            `;

            // Hover & Click Inspector
            col.addEventListener("mouseenter", () => showSegmentDetail(seg));
            col.addEventListener("click", () => {
                document.querySelectorAll(".timeline-col").forEach(c => c.classList.remove("active"));
                col.classList.add("active");
                showSegmentDetail(seg);
                // Seek video to this second
                if (videoPlayer && !isNaN(videoPlayer.duration)) {
                    videoPlayer.currentTime = seg.start_time;
                }
            });

            timelineChart.appendChild(col);
        });
    }

    function showSegmentDetail(seg) {
        const isSegReal = seg.prediction === "REAL";
        segmentInspector.innerHTML = `
            <div class="inspector-stats">
                <div>Window: <span>${seg.start_time}s – ${seg.end_time}s</span></div>
                <div>Status: <span style="color: ${isSegReal ? 'var(--color-real)' : 'var(--color-fake)'}">${seg.prediction}</span></div>
                <div>p_m: <span>${seg.final_prob.toFixed(3)}</span></div>
                <div>p_v: <span>${seg.visual_prob.toFixed(3)}</span></div>
                <div>p_a: <span>${seg.audio_prob.toFixed(3)}</span></div>
            </div>
        `;
    }
});
